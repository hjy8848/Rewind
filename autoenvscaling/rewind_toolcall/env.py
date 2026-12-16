"""Load EnvFactory-style tool modules and run them with one private state per episode.

A tool module defines a FastMCP instance named `mcp`, module-level API objects, and the
`load_scenario` / `save_scenario` tools. The modules are not part of this repository; point
`ToolLibrary` at a checkout of them. FastMCP itself is replaced by a registry that only records
the decorated functions, so the `mcp` package is not needed.
"""

import asyncio
import importlib.util
import inspect
import json
import os
import random
import sys
import threading
import time
import types
from pathlib import Path

from pydantic import Field, create_model

ONLINE_SERVERS = frozenset({"ClinicalTrialsGov", "OpenLibrary", "WikipediaServer"})
HIDDEN_TOOLS = frozenset({"load_scenario", "save_scenario"})
_STUBBED = ("mcp", "mcp.server", "mcp.server.fastmcp")


class ToolError(RuntimeError):
    """A tool library problem (unknown server, unusable module)."""


class _Registry:
    def __init__(self, *args, **kwargs):
        self.functions = {}

    def tool(self, *args, **kwargs):
        def register(function):
            self.functions[kwargs.get("name") or function.__name__] = function
            return function
        return register


def plain(value):
    """A JSON-compatible copy (pydantic models dumped, anything else stringified)."""
    return json.loads(json.dumps(value, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o)))


def _schema(server, name, function):
    fields = {}
    for parameter in inspect.signature(function).parameters.values():
        annotation = parameter.annotation if parameter.annotation is not parameter.empty else str
        default = ... if parameter.default is parameter.empty else parameter.default
        fields[parameter.name] = (annotation, Field(default))
    parameters = create_model(f"{name}Arguments", **fields).model_json_schema()
    parameters.pop("title", None)
    return {"type": "function", "function": {
        "name": f"{server}-{name}", "description": inspect.getdoc(function) or "", "parameters": parameters,
    }}


def pin_timezone():
    """Some tools compute with local time, and the EnvFactory rows were produced in UTC+8.

    Without a fixed zone the same reference gives different states on different machines. Windows
    cannot change the zone of a running process, so build and train on Linux.
    """
    if hasattr(time, "tzset"):
        os.environ["TZ"] = "CST-8"
        time.tzset()


class ToolLibrary:
    def __init__(self, tools_dir):
        pin_timezone()
        self.tools_dir = Path(tools_dir)
        self.extra_paths = {}  # servers added at run time: name -> module file
        self._loaded = {}
        self._schemas = {}
        self.lock = threading.RLock()

    def path(self, server: str) -> Path:
        return Path(self.extra_paths.get(server) or self.tools_dir / f"{server}.py")

    def has(self, server: str) -> bool:
        return server not in ONLINE_SERVERS and server.isidentifier() and self.path(server).is_file()

    def add_server(self, server: str, path: Path) -> None:
        if not server.isidentifier() or server in ONLINE_SERVERS:
            raise ToolError(f"Invalid server name: {server}")
        if self.has(server) and self.path(server).resolve() != Path(path).resolve():
            raise ToolError(f"Server already exists: {server}")
        self.extra_paths[server] = str(path)
        self.load(server)

    def load(self, server: str):
        """(module, API object names, tool functions) for one server."""
        with self.lock:
            if server in self._loaded:
                return self._loaded[server]
            if not self.has(server):
                raise ToolError(f"Unknown or online-only server: {server}")
            path = self.path(server)
            spec = importlib.util.spec_from_file_location(f"toolcall_env_{server}_{id(self)}", path)
            module = importlib.util.module_from_spec(spec)
            saved = {name: sys.modules.get(name) for name in _STUBBED}
            stubs = {name: types.ModuleType(name) for name in _STUBBED}
            stubs["mcp.server.fastmcp"].FastMCP = _Registry
            sys.modules.update(stubs)
            sys.modules[spec.name] = module  # pydantic resolves annotations through it
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(spec.name, None)
                raise
            finally:
                for name, previous in saved.items():
                    if previous is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = previous
            holders = [name for name, value in vars(module).items()
                       if not isinstance(value, type) and type(value).__module__ == module.__name__
                       and hasattr(value, "load_scenario")]
            registry = getattr(module, "mcp", None)
            if not isinstance(registry, _Registry) or not holders or not hasattr(module, "load_scenario") \
                    or not hasattr(module, "save_scenario"):
                raise ToolError(f"{server} is not a scenario tool module")
            self._loaded[server] = module, holders, registry.functions
            return self._loaded[server]

    def schemas(self, servers) -> list[dict]:
        result = []
        for server in servers:
            if server not in self._schemas:
                _, _, functions = self.load(server)
                self._schemas[server] = [_schema(server, name, function)
                                         for name, function in functions.items() if name not in HIDDEN_TOOLS]
            result.extend(self._schemas[server])
        return result

    def session(self, servers, initial: dict) -> "Session":
        return Session(self, servers, initial)


class Session:
    """One independent copy of the environment state."""

    def __init__(self, library: ToolLibrary, servers, initial: dict):
        self.library, self.servers = library, list(servers)
        self._objects = {}
        for server in self.servers:
            module, holders, _ = library.load(server)
            with library.lock:
                self._objects[server] = {name: type(getattr(module, name))() for name in holders}
                self._bind(server)
                # A private copy: tool code may keep and mutate the objects it was given.
                module.load_scenario(json.loads(json.dumps(initial[server])))

    def _bind(self, server):
        module, _, functions = self.library.load(server)
        for name, value in self._objects[server].items():
            setattr(module, name, value)
        return module, functions

    def call(self, name: str, arguments) -> tuple[bool, str]:
        """Run `Server-tool`; returns (succeeded, observation text)."""
        server, _, tool = str(name).partition("-")
        if server not in self._objects or tool in HIDDEN_TOOLS:
            return False, f"Error: unknown tool {name}"
        if not isinstance(arguments, dict):
            return False, "Error: arguments must be a JSON object"
        with self.library.lock:
            _, functions = self._bind(server)
            if tool not in functions:
                return False, f"Error: unknown tool {name}"
            # Some tools use `random`; the same call must give the same result on every replay.
            previous = random.getstate()
            random.seed(f"{name}:{json.dumps(arguments, sort_keys=True)}")
            try:
                output = functions[tool](**json.loads(json.dumps(arguments)))
                if inspect.isawaitable(output):
                    output = asyncio.run(output)
                text = output if isinstance(output, str) else json.dumps(plain(output), ensure_ascii=False)
            except Exception as error:  # a bad call is an observation, not a crash
                return False, f"Error: {type(error).__name__}: {str(error)[:300]}"
            finally:
                random.setstate(previous)
        return True, text

    def state(self) -> dict:
        result = {}
        with self.library.lock:
            for server in self.servers:
                module, _ = self._bind(server)
                result[server] = plain(module.save_scenario())
        return result

    # Saving is the module's own serialisation; restoring goes through load_scenario again.
    def save(self) -> dict:
        return self.state()

    @classmethod
    def restore(cls, library: ToolLibrary, snapshot: dict) -> "Session":
        return cls(library, snapshot, snapshot)
