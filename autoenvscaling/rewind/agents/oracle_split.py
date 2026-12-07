"""Trial-only agent for independent prefix and suffix exec calls."""

from harbor.agents.nop import NopAgent

from autoenvscaling.rewind.agents.prefix_pi import (
    WorkspaceArtifactError,
    check_workspace,
    diagnostics_dir,
    execute_script,
)


class OracleSplitAgent(NopAgent):
    @staticmethod
    def name() -> str:
        return "rewind-oracle-split"

    def __init__(self, *args, mode, k, prefix_b64, suffix_b64="", prefix_timeout_sec=120,
                 strict_anti_cheat_check=False, **kwargs):
        super().__init__(*args, **kwargs)
        if mode != "suffix" or k < 1 or not prefix_b64 or not suffix_b64:
            raise ValueError("oracle split requires suffix mode and nonempty prefix and suffix")
        self.prefix = prefix_b64
        self.suffix = suffix_b64
        self.timeout = prefix_timeout_sec
        self.strict = strict_anti_cheat_check

    async def run(self, instruction, environment, context):
        diagnostics = diagnostics_dir(self.logs_dir)
        if not await execute_script(environment, self.prefix, diagnostics, "prefix", self.timeout):
            return
        if self.strict:
            try:
                await check_workspace(environment, self.timeout)
            except WorkspaceArtifactError:
                return
            (diagnostics / "rewind-workspace-clean").touch()
        (diagnostics / "rewind-prefix-ok").touch()
        await execute_script(environment, self.suffix, diagnostics, "suffix", self.timeout)
