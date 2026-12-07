"""Harbor's Singularity backend running inside an isolated worker network."""

from pathlib import Path

from harbor.environments.singularity.singularity import SingularityEnvironment
from harbor.models.task.config import NetworkMode


class OfflineSingularity(SingularityEnvironment):
    @property
    def capabilities(self):
        return super().capabilities.model_copy(update={
            "disable_internet": True, "network_allowlist": True,
            "network_allowlist_ipv4_addresses": True,
        })

    def __init__(self, *args, **kwargs):
        links = {line.partition(":")[0].strip() for line in
                 Path("/proc/net/dev").read_text().splitlines()[2:]}
        if links != {"lo"}:
            raise RuntimeError("the offline Harbor worker requires a loopback-only network")
        super().__init__(*args, **kwargs)

    def validate_network_policy_support(self, network_policy=None):
        policy = network_policy or self._network_policy
        if policy.network_mode == NetworkMode.ALLOWLIST and set(policy.allowed_hosts) != {"127.0.0.1"}:
            raise ValueError("the offline Harbor worker can allow only its loopback model relay")
        super().validate_network_policy_support(policy)

    def _resolve_user(self, user):
        resolved = super()._resolve_user(user)
        if resolved in (None, "root", 0, "0"):
            # Apptainer already runs the server as namespace UID 0. Calling su
            # for the same UID would require setgroups on a root-only mapping.
            return None
        raise ValueError(f"the offline worker cannot switch to unmapped user {resolved!r}")
