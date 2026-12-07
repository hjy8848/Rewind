"""Harbor Pi agent for SIF images with the pinned Pi release preinstalled."""

import os

from harbor.agents.installed.pi import Pi


class OfflinePi(Pi):
    def _build_custom_models_json(self, access, model_id):
        config = super()._build_custom_models_json(access, model_id)
        if config and os.environ.get("AES_SOLVER_REASONING") == "1":
            for provider in config["providers"].values():
                for model in provider["models"]:
                    model["reasoning"] = True
        return config

    async def install(self, environment):
        result = await self.exec_as_agent(
            environment, command="mkdir -p ~/.nvm && touch ~/.nvm/nvm.sh && pi --version")
        if result.return_code != 0:
            raise RuntimeError("the offline solver requires Pi in the task's base SIF")
