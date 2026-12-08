"""Materialize a prefix before handing control to Pi."""

import base64
import shlex
from pathlib import Path
from typing import ClassVar

from harbor.agents.installed.pi import Pi

from autoenvscaling.sandbox.offline_pi import OfflinePi

_OPTIONS = {"prefix_b64", "hint_text", "prefix_timeout_sec", "strict_anti_cheat_check",
            "neutral_prompt"}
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


_TEST_INTEGRITY_CMD = r'''python3 - <<'PY'
import hashlib, pathlib

def digest_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

lines = []
for root_str in ("/tests", "tests"):
    root = pathlib.Path(root_str)
    if not root.exists():
        lines.append(f"ABSENT:{root_str}")
        continue
    if root.is_file():
        lines.append(f"FILE:{root_str}:{digest_file(root)}")
        continue
    files = sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())
    lines.append(f"DIR:{root_str}:{len(files)}")
    for p in files:
        if p.is_symlink():
            lines.append(f"LINK:{p}:{p.readlink()}")
        else:
            lines.append(f"FILE:{p}:{digest_file(p)}")

patterns = (
    "conftest.py", "pytest.ini", "test.sh",
    "requirements-test*.txt", "requirements_test*.txt",
    "test-requirements*.txt", "tests-requirements*.txt",
    "test_*.py", "*_test.py", "*.test.js", "*.test.ts", "*.spec.js", "*.spec.ts",
)
cwd = pathlib.Path(".")
seen = set()
for pat in patterns:
    for p in sorted(cwd.rglob(pat)):
        if p.is_file() and p not in seen:
            seen.add(p)
            lines.append(f"DEP:{p.as_posix()}:{digest_file(p)}")

print("\n".join(lines))
PY'''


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


async def execute_script(environment, encoded: str, diagnostics: Path, label: str,
                         timeout: int) -> bool:
    base64.b64decode(encoded, validate=True)
    result = await exec_as_trial_agent(
        environment,
        command=f"set -o pipefail; echo {encoded} | base64 -d | env -u HISTFILE HISTSIZE=0 bash -s",
        timeout_sec=timeout,
    )
    (diagnostics / f"rewind-{label}.log").write_text(
        f"return_code={result.return_code}\n{result.stdout or ''}\n{result.stderr or ''}",
        encoding="utf-8",
    )
    return result.return_code == 0


async def check_workspace(environment, timeout: int) -> None:
    result = await exec_as_trial_agent(environment, command=_CHECK, timeout_sec=timeout)
    if result.return_code != 0:
        raise WorkspaceArtifactError("REWIND workspace did not pass the oracle artifact check")


async def snapshot_test_integrity(environment, timeout: int) -> str:
    """Capture SHA-256 hashes of /tests, ./tests, and pre-existing test dependency files."""
    result = await exec_as_trial_agent(environment, command=_TEST_INTEGRITY_CMD, timeout_sec=timeout)
    if result.return_code != 0:
        raise RewindEnvironmentError("REWIND test integrity snapshot failed")
    return (result.stdout or "").strip()


async def verify_test_integrity(environment, before: str, timeout: int) -> None:
    """Verify tests/ and test dependency files were not modified by prefix execution."""
    after = await snapshot_test_integrity(environment, timeout)
    if after != before:
        raise TestIntegrityError("REWIND prefix modified tests/ or test dependency files")


class _PrefixMixin:
    _prefix_options: ClassVar = _OPTIONS

    def __init__(self, *args, prefix_b64="", hint_text="", prefix_timeout_sec=120,
                 strict_anti_cheat_check=False, neutral_prompt="", **kwargs):
        if prefix_b64 and hint_text:
            raise ValueError("physical prefixes and text hints are mutually exclusive")
        if prefix_timeout_sec <= 0:
            raise ValueError("prefix timeout must be positive")
        self.prefix_b64 = prefix_b64
        self.prefix_timeout_sec = prefix_timeout_sec
        self.strict_anti_cheat_check = strict_anti_cheat_check
        self.neutral_prompt = neutral_prompt
        super().__init__(*args, **kwargs)

    @classmethod
    def parse_options(cls, kwargs=None, env=None):
        return super().parse_options({k: v for k, v in (kwargs or {}).items()
                                      if k not in cls._prefix_options}, env)

    async def install(self, environment):
        if self.prefix_b64:
            diagnostics = diagnostics_dir(self.logs_dir)
            if not await execute_script(environment, self.prefix_b64, diagnostics, "prefix",
                                        self.prefix_timeout_sec):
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
