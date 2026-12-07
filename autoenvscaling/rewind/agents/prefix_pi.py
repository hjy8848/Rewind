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
    '&& test -z "$(find . -name solve.sh -print -quit)"'
)


def encode_script(preamble: str, script: str) -> str:
    return base64.b64encode(f"set -eo pipefail\n{preamble}{script}".encode()).decode("ascii")


async def execute_script(execute, encoded: str, logs_dir: Path, label: str, timeout: int) -> None:
    base64.b64decode(encoded, validate=True)
    try:
        result = await execute(
            command=f"echo {encoded} | base64 -d | env -u HISTFILE HISTSIZE=0 bash -s",
            timeout_sec=timeout,
        )
    except Exception as error:  # noqa: BLE001 - backend errors may echo the encoded script
        raise RuntimeError(f"REWIND {label} exec failed: {type(error).__name__}") from None
    (logs_dir / f"rewind-{label}.log").write_text(
        f"return_code={result.return_code}\n{result.stdout or ''}\n{result.stderr or ''}",
        encoding="utf-8",
    )
    if result.return_code != 0:
        raise RuntimeError(f"REWIND {label} failed with exit code {result.return_code}")


async def check_workspace(execute, timeout: int) -> None:
    result = await execute(command=_CHECK, timeout_sec=timeout)
    if result.return_code != 0:
        raise RuntimeError("REWIND workspace contains oracle or shell history artifacts")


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
            async def execute(**kwargs):
                return await self.exec_as_agent(environment, **kwargs)

            await execute_script(execute, self.prefix_b64, self.logs_dir, "prefix",
                                 self.prefix_timeout_sec)
            if self.strict_anti_cheat_check:
                await check_workspace(execute, self.prefix_timeout_sec)
                (self.logs_dir / "rewind-workspace-clean").touch()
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
