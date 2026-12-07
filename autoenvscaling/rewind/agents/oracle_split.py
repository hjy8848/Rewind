"""Trial-only agent for independent prefix and suffix exec calls."""

from harbor.agents.nop import NopAgent

from autoenvscaling.rewind.agents.prefix_pi import check_workspace, execute_script


class OracleSplitAgent(NopAgent):
    @staticmethod
    def name() -> str:
        return "rewind-oracle-split"

    def __init__(self, *args, mode, k, prefix_b64, suffix_b64="", prefix_timeout_sec=120,
                 strict_anti_cheat_check=False, **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ("prefix", "suffix") or k < 1 or not prefix_b64:
            raise ValueError("oracle split requires a mode and a positive prefix length")
        if (mode == "suffix") != bool(suffix_b64):
            raise ValueError("suffix commands are required exactly in suffix mode")
        self.prefix = prefix_b64
        self.suffix = suffix_b64
        self.timeout = prefix_timeout_sec
        self.strict = strict_anti_cheat_check

    async def run(self, instruction, environment, context):
        await execute_script(environment.exec, self.prefix, self.logs_dir, "prefix", self.timeout)
        if self.strict:
            await check_workspace(environment.exec, self.timeout)
            (self.logs_dir / "rewind-workspace-clean").touch()
        (self.logs_dir / "rewind-prefix-ok").touch()
        if self.suffix:
            await execute_script(environment.exec, self.suffix, self.logs_dir, "suffix", self.timeout)
