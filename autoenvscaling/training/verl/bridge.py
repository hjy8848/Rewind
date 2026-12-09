"""Host-side veRL client over the shared Rewind batch protocol."""

from autoenvscaling.training.miles.bridge import MilesBridgeTrainer


class VerlBridgeTrainer(MilesBridgeTrainer):
    worker_name = "veRL"

    def __init__(self, control_dir, *, public_base_url=None):
        super().__init__(control_dir, public_base_url=public_base_url, confirm_updates=True)
