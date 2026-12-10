"""Host-side veRL client over the shared Rewind batch protocol."""

from autoenvscaling.training.miles.bridge import MilesBridgeTrainer
from autoenvscaling.trajectories.export import read_jsonl

WORKER_ERROR = "worker_error.jsonl"
POLL_SECONDS = 0.5


class VerlBridgeTrainer(MilesBridgeTrainer):
    worker_name = "veRL"

    def __init__(self, control_dir, *, public_base_url=None, solver_timeout_s=None):
        super().__init__(control_dir, public_base_url=public_base_url, confirm_updates=True,
                         poll_s=POLL_SECONDS, timeout_s=3600, solver_timeout_s=solver_timeout_s)

    def _check_worker(self):
        path = self.control_dir / WORKER_ERROR
        if path.is_file():
            [failure] = read_jsonl(path)
            raise RuntimeError(f"veRL worker failed: {failure['error']}")
