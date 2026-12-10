"""Reuse a simple Harbor Docker build while giving every trial a fresh container."""

import asyncio
import os
from typing import ClassVar

from harbor.environments.docker.docker import DockerEnvironment
from harbor.utils.container_cache import docker_build_context_hash

from autoenvscaling.sandbox.docker_backend import run_command


class RewindDockerEnvironment(DockerEnvironment):
    _cached_images: ClassVar[dict[str, str]] = {}
    _cache_locks: ClassVar[dict[str, asyncio.Lock]] = {}
    _rewind_keep_image = False

    async def start(self, force_build: bool):
        if (force_build or self._uses_compose or self._is_windows_container
                or self.task_env_config.docker_image):
            await super().start(force_build)
            return

        key = docker_build_context_hash(context=self.environment_dir,
                                        platform=os.environ.get("DOCKER_DEFAULT_PLATFORM"))
        lock = self._cache_locks.setdefault(key, asyncio.Lock())
        async with lock:
            image = self._cached_images.get(key)
            if image is None:
                await super().start(force_build=False)
                result = await self._run_docker_compose_command(["images", "-q", "main"])
                [image_id] = result.stdout.split()
                image = f"rewind-harbor:{key}-{image_id.removeprefix('sha256:')[:12]}"
                tagged = await run_command(self._engine_cmd("image", "tag", image_id, image),
                                           timeout=30)
                if tagged.returncode:
                    raise RuntimeError(f"Could not retain Harbor image {image_id}: "
                                       f"{tagged.stderr.decode(errors='replace')}")
                self._cached_images[key] = image
                self._rewind_keep_image = True
                return

        # Keep the task's original build context and the usual Harbor trial mounts and verifier.
        self.task_env_config = self.task_env_config.model_copy(update={"docker_image": image})
        self._env_vars.prebuilt_image_name = image
        self._rewind_keep_image = True
        await super().start(force_build=False)

    async def _run_docker_compose_command(self, command, *args, **kwargs):
        if self._rewind_keep_image:
            if command[:3] == ["down", "--rmi", "local"]:
                command = ["down", *command[3:]]
            elif self._use_prebuilt and command[0] == "up":
                command = ["up", "--pull", "never", *command[1:]]
        return await super()._run_docker_compose_command(command, *args, **kwargs)
