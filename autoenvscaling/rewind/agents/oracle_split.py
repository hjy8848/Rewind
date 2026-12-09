"""Trial-only agent for independent prefix and suffix exec calls."""

from harbor.agents.nop import NopAgent

from autoenvscaling.rewind.agents.prefix_pi import (
    TestIntegrityError,
    WorkspaceArtifactError,
    check_workspace,
    diagnostics_dir,
    execute_script,
    snapshot_test_integrity,
    verify_test_integrity,
)


class OracleSplitAgent(NopAgent):
    @staticmethod
    def name() -> str:
        return "rewind-oracle-split"

    def __init__(self, *args, mode, k, prefix_b64, suffix_b64="", prefix_timeout_sec=120,
                 strict_anti_cheat_check=False, allow_prefix_failure=False, solution_dir="",
                 **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ("prefix", "suffix") or k < 1 or not prefix_b64:
            raise ValueError("oracle split requires prefix or suffix mode with k >= 1 and nonempty prefix")
        if mode == "suffix" and not suffix_b64:
            raise ValueError("oracle split suffix mode requires nonempty suffix")
        self.mode = mode
        self.prefix = prefix_b64
        self.suffix = suffix_b64
        self.timeout = prefix_timeout_sec
        self.strict = strict_anti_cheat_check
        self.allow_prefix_failure = allow_prefix_failure
        self.solution_dir = solution_dir

    async def run(self, instruction, environment, context):
        diagnostics = diagnostics_dir(self.logs_dir)
        before_tests = await snapshot_test_integrity(environment, self.timeout)
        exec_kw = {"solution_dir": self.solution_dir} if self.solution_dir else {}
        executed = await execute_script(environment, self.prefix, diagnostics, "prefix",
                                        self.timeout, **exec_kw)
        if not executed and not self.allow_prefix_failure:
            return
        try:
            await verify_test_integrity(environment, before_tests, self.timeout)
        except TestIntegrityError:
            (diagnostics / "rewind-test-integrity-failed").touch()
            return
        if self.strict:
            try:
                await check_workspace(environment, self.timeout)
            except WorkspaceArtifactError:
                return
            (diagnostics / "rewind-workspace-clean").touch()
        marker = "rewind-prefix-ok" if executed else "rewind-prefix-failed-cleanly"
        (diagnostics / marker).touch()
        if self.mode == "suffix":
            await execute_script(environment, self.suffix, diagnostics, "suffix",
                                 self.timeout, **exec_kw)
