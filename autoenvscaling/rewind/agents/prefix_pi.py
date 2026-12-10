"""Materialize a prefix before handing control to Pi."""

import base64
import json
import secrets
import shlex
import tarfile
import tempfile
import zlib
from pathlib import Path
from typing import ClassVar

from harbor.agents.installed.pi import Pi

from autoenvscaling.sandbox.offline_pi import OfflinePi

_OPTIONS = {"prefix_b64", "hint_text", "prefix_timeout_sec", "strict_anti_cheat_check",
            "neutral_prompt", "solution_dir"}
_CHECK = (
    'test ! -s "${HOME}/.bash_history" && test ! -e /solution/solve.sh '
    '&& oracle=$(find . -name solve.sh -print -quit) && test -z "$oracle" '
    '&& { rewind=$(find / -xdev \\( -name "rewind-prefix*" -o -name "rewind-suffix*" '
    '-o -name "rewind-workspace-*" \\) -print -quit 2>/dev/null) || :; } '
    '&& test -z "$rewind"'
)


class RewindEnvironmentError(RuntimeError):
    """The backend did not complete a REWIND shell operation."""


class WorkspaceArtifactError(RuntimeError):
    """The workspace failed the oracle artifact check."""


class TestIntegrityError(WorkspaceArtifactError):
    """A prefix modified tests/ or test dependency files."""


_TEST_INTEGRITY_SCRIPT = r'''import base64, fnmatch, hashlib, json, os, pathlib, zlib

SKIP = {".git", ".venv", "node_modules", "__pycache__"}
PATTERNS = (
    "conftest.py", "pytest.ini", "test.sh",
    "requirements-test*.txt", "requirements_test*.txt",
    "test-requirements*.txt", "tests-requirements*.txt",
    "test_*.py", "*_test.py", "*.test.js", "*.test.ts", "*.spec.js", "*.spec.ts",
)
LIMIT = 500

def fingerprint(p):
    if p.is_symlink():
        return ["link", os.readlink(p)]
    if p.is_file():
        digest = hashlib.sha256()
        with p.open("rb") as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                digest.update(chunk)
        return ["file", digest.hexdigest()]
    return None

def files(root):
    if root.name in SKIP:
        return
    if root.is_symlink() or root.is_file():
        yield root
        return
    if not root.is_dir():
        return
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for name in dirs + names:
            path = pathlib.Path(directory) / name
            if name not in SKIP and (path.is_symlink() or path.is_file()):
                yield path

tests = {str(p): fingerprint(p) for root in (pathlib.Path("/tests"), pathlib.Path("tests"))
         for p in files(root)}
deps = {}
if previous_paths is not None:
    paths = json.loads(zlib.decompress(base64.b64decode(previous_paths)))
    deps = {name: fingerprint(pathlib.Path(name)) for name in paths}
else:
    candidates = []
    for count, p in enumerate(files(pathlib.Path(".")), 1):
        if count > LIMIT:
            candidates.clear()
            break
        if p.parts[0] != "tests" and any(fnmatch.fnmatchcase(p.name, pat) for pat in PATTERNS):
            candidates.append(p)
    deps = {str(p): fingerprint(p) for p in candidates}
print(json.dumps({"tests": tests, "deps": deps}, sort_keys=True))
'''


def diagnostics_dir(agent_logs: Path) -> Path:
    directory = agent_logs.parent / "rewind"
    directory.mkdir(mode=0o700, exist_ok=True)
    return directory


async def exec_as_trial_agent(environment, **kwargs):
    # Harbor's installed agent uses user=None for exec_as_agent, which also
    # selects the default trial user for an import-path agent.
    try:
        return await environment.exec(user=None, **kwargs)
    except Exception as error:  # noqa: BLE001 - backend errors may echo oracle commands
        raise RewindEnvironmentError(f"REWIND environment exec failed: {type(error).__name__}") from None


def encode_script(preamble: str, script: str) -> str:
    return base64.b64encode(f"set -eo pipefail\n{preamble}{script}".encode()).decode("ascii")


def _pack_solution_helpers(solution_dir: str) -> Path | None:
    """Tar helper files from solution/ (excluding solve.sh) into a temp file on the host."""
    if not solution_dir:
        return None
    root = Path(solution_dir)
    if not root.is_dir():
        return None
    entries = [p for p in sorted(root.iterdir()) if p.name != "solve.sh"]
    if not entries:
        return None
    with tempfile.NamedTemporaryFile(prefix="rewind-sol-", suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    with tarfile.open(tmp_path, "w:gz") as archive:
        for entry in entries:
            archive.add(entry, arcname=entry.name)
    return tmp_path


async def execute_script(environment, encoded: str, diagnostics: Path, label: str,
                         timeout: int, *, solution_dir: str = "") -> bool:
    base64.b64decode(encoded, validate=True)
    helpers_tar = _pack_solution_helpers(solution_dir) if hasattr(environment, "upload_file") else None
    if helpers_tar is None:
        result = await exec_as_trial_agent(
            environment,
            command=f"set -o pipefail; echo {encoded} | base64 -d | env -u HISTFILE HISTSIZE=0 bash -s",
            timeout_sec=timeout,
        )
    else:
        stage = f"/tmp/.rewind_sol_{secrets.token_hex(6)}"
        try:
            mk = await exec_as_trial_agent(
                environment,
                command=f"mkdir -p {stage} && chmod 700 {stage}",
                timeout_sec=timeout,
            )
            if mk.return_code != 0:
                raise RewindEnvironmentError("REWIND failed to create solution staging directory")
            try:
                await environment.upload_file(str(helpers_tar), f"{stage}/helpers.tar.gz")
            except Exception as error:  # noqa: BLE001
                raise RewindEnvironmentError(
                    f"REWIND solution helper upload failed: {type(error).__name__}"
                ) from None
            result = await exec_as_trial_agent(
                environment,
                command=(
                    f"set -o pipefail; "
                    f"tar -xzf {stage}/helpers.tar.gz -C {stage} && "
                    f"rm -f {stage}/helpers.tar.gz && "
                    f"echo {encoded} | base64 -d > {stage}/solve.sh && "
                    f"env -u HISTFILE HISTSIZE=0 bash {stage}/solve.sh"
                ),
                timeout_sec=timeout,
            )
        finally:
            helpers_tar.unlink(missing_ok=True)
            try:
                await exec_as_trial_agent(environment, command=f"rm -rf {stage}", timeout_sec=timeout)
            except RewindEnvironmentError:
                (diagnostics / f"rewind-{label}-cleanup-failed").touch()
    (diagnostics / f"rewind-{label}.log").write_text(
        f"return_code={result.return_code}\n{result.stdout or ''}\n{result.stderr or ''}",
        encoding="utf-8",
    )
    return result.return_code == 0


async def check_workspace(environment, timeout: int) -> None:
    result = await exec_as_trial_agent(environment, command=_CHECK, timeout_sec=timeout)
    if result.return_code != 0:
        raise WorkspaceArtifactError("REWIND workspace did not pass the oracle artifact check")


async def _test_integrity_posix(environment, timeout: int) -> dict:
    """Fallback integrity snapshot for minimal containers without python3 (e.g. pure C/Alpine)."""
    script = (
        "for root in /tests tests; do "
        "[ -e \"$root\" ] || continue; "
        "find \"$root\" \\( -type f -o -type l \\) 2>/dev/null | LC_ALL=C sort | "
        "while IFS= read -r f; do "
        "if [ -L \"$f\" ]; then printf 'L\\t%s\\t%s\\n' \"$f\" \"$(readlink \"$f\")\"; "
        "elif command -v sha256sum >/dev/null 2>&1; then printf 'F\\t%s\\t%s\\n' \"$f\" \"$(sha256sum \"$f\" | awk '{print $1}')\"; "
        "else printf 'F\\t%s\\t%s\\n' \"$f\" \"$(cksum \"$f\" | awk '{print $1\":\"$2}')\"; fi; "
        "done; done"
    )
    result = await exec_as_trial_agent(environment, command=script, timeout_sec=timeout)
    if result.return_code != 0:
        raise RewindEnvironmentError("REWIND test integrity snapshot failed")
    tests = {}
    for line in (result.stdout or "").splitlines():
        parts = line.split("\t", 2)
        if len(parts) == 3:
            kind, path, val = parts
            tests[path] = ["link" if kind == "L" else "file", val]
    return {"tests": tests, "deps": {}}


async def _test_integrity(environment, timeout: int, dependency_paths=None) -> dict:
    encoded = None
    if dependency_paths is not None:
        encoded = base64.b64encode(zlib.compress(json.dumps(dependency_paths).encode())).decode()
    command = f"python3 - <<'PY'\nprevious_paths = {encoded!r}\n{_TEST_INTEGRITY_SCRIPT}PY"
    result = await exec_as_trial_agent(environment, command=command, timeout_sec=timeout)
    if result.return_code == 127:
        return await _test_integrity_posix(environment, timeout)
    if result.return_code != 0:
        raise RewindEnvironmentError("REWIND test integrity snapshot failed")
    try:
        return json.loads(result.stdout or "")
    except ValueError as error:
        raise RewindEnvironmentError("REWIND test integrity snapshot was invalid") from error


async def snapshot_test_integrity(environment, timeout: int) -> dict:
    """Capture hashes of tests and pre-existing test dependencies in a bounded scan."""
    return await _test_integrity(environment, timeout)


async def verify_test_integrity(environment, before: dict, timeout: int) -> None:
    """Check all test files and only the previously recorded dependency paths."""
    after = await _test_integrity(environment, timeout, list(before["deps"]))
    if after != before:
        raise TestIntegrityError("REWIND prefix modified tests/ or test dependency files")


class _PrefixMixin:
    _prefix_options: ClassVar = _OPTIONS

    def __init__(self, *args, prefix_b64="", hint_text="", prefix_timeout_sec=120,
                 strict_anti_cheat_check=False, neutral_prompt="", solution_dir="", **kwargs):
        if prefix_b64 and hint_text:
            raise ValueError("physical prefixes and text hints are mutually exclusive")
        if prefix_timeout_sec <= 0:
            raise ValueError("prefix timeout must be positive")
        self.prefix_b64 = prefix_b64
        self.prefix_timeout_sec = prefix_timeout_sec
        self.strict_anti_cheat_check = strict_anti_cheat_check
        self.neutral_prompt = neutral_prompt
        self.solution_dir = solution_dir
        super().__init__(*args, **kwargs)

    @classmethod
    def parse_options(cls, kwargs=None, env=None):
        return super().parse_options({k: v for k, v in (kwargs or {}).items()
                                      if k not in cls._prefix_options}, env)

    async def install(self, environment):
        if self.prefix_b64:
            diagnostics = diagnostics_dir(self.logs_dir)
            exec_kw = {"solution_dir": self.solution_dir} if self.solution_dir else {}
            if not await execute_script(environment, self.prefix_b64, diagnostics, "prefix",
                                        self.prefix_timeout_sec, **exec_kw):
                raise RuntimeError("REWIND prefix returned a nonzero exit code")
            (diagnostics / "rewind-prefix-ok").touch()
            if self.strict_anti_cheat_check:
                await check_workspace(environment, self.prefix_timeout_sec)
                (diagnostics / "rewind-workspace-clean").touch()
        await super().install(environment)

    def build_cli_flags(self):
        flags = super().build_cli_flags()
        if self.neutral_prompt:
            return f"{flags} --append-system-prompt {shlex.quote(self.neutral_prompt)}"
        return flags


class PrefixPi(_PrefixMixin, OfflinePi):
    """Pi preinstalled in an offline SIF."""


class NetworkPrefixPi(_PrefixMixin, Pi):
    """Pi installed by Harbor on the configured backend."""
