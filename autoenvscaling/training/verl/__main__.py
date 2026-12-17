"""Launch a veRL 0.9.1 FSDP2 worker for Rewind on Ascend."""

import argparse
from pathlib import Path

from autoenvscaling.training.batch_bridge import STOP_FILE
from autoenvscaling.training.verl.bridge import WORKER_ERROR
from autoenvscaling.trajectories.export import write_jsonl_atomic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Local Qwen checkpoint on the training host")
    parser.add_argument("--served-model", help="Override the model name advertised by the rollout API")
    parser.add_argument("--out", type=Path, required=True, help="veRL checkpoint directory")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "npu"), default="auto",
                        help="Accelerator device type (auto detects cuda vs npu)")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Context limit per trajectory")
    parser.add_argument("--token-budget", type=int, help="Optional token limit per optimizer update")
    parser.add_argument("--rollout", choices=("vllm", "sglang"), default="vllm")
    parser.add_argument("--rollout-tp", type=int, default=1, help="Tensor parallel size per rollout replica")
    parser.add_argument("--router-host", default="127.0.0.1", help="Worker router bind address")
    parser.add_argument("--router-port", type=int, help="Fixed worker router port for a tunnel")
    parser.add_argument("--save-freq", type=int, default=1, help="Save checkpoint every N steps (default 1)")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="Inject chat_template_kwargs.enable_thinking=false on rollout and training")
    parser.add_argument("--max-turns", type=int, help="Hard cap on assistant turns per episode in rollout router")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="veRL Hydra override")
    args = parser.parse_args(argv)
    if min(args.steps, args.devices, args.max_tokens, args.rollout_tp) < 1 or args.lr <= 0:
        parser.error("steps, devices, token limits and learning rate must be positive")
    if args.token_budget is not None and args.token_budget < 1:
        parser.error("--token-budget must be positive")
    if args.devices % args.rollout_tp:
        parser.error("--devices must be divisible by --rollout-tp")

    error_path = args.bridge_dir.resolve() / WORKER_ERROR
    (error_path.parent / STOP_FILE).unlink(missing_ok=True)
    error_path.unlink(missing_ok=True)
    try:
        launch(args)
    except Exception as exc:
        write_jsonl_atomic(error_path, [{"error": f"{type(exc).__name__}: {exc}"}])
        raise
    return 0


def launch(args):
    import ray
    import verl.trainer
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.main_ppo_v0 import BaseTaskRunner
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.config import HFModelConfig

    from autoenvscaling.training.verl.worker import run_updates

    @ray.remote
    class RewindTaskRunner(BaseTaskRunner):
        def run(self, config):
            actor, worker_group = self.add_actor_rollout_worker(config)
            self.add_ref_policy_worker(config, actor)
            model = omega_conf_to_dataclass(config.actor_rollout_ref.model, dataclass_type=HFModelConfig)
            # The base trainer initializes a dataloader for checkpoint bookkeeping.
            # Rewind supplies every actual training row through the shared bridge.
            trainer = RayPPOTrainer(
                config=config, tokenizer=model.tokenizer, processor=model.processor,
                role_worker_mapping=self.role_worker_mapping,
                resource_pool_manager=self.init_resource_pool_mgr(config),
                ray_worker_group_cls=worker_group, train_dataset=[0], val_dataset=[0],
            )
            try:
                trainer.init_workers()
                run_updates(trainer, args.bridge_dir.resolve(), model=args.served_model,
                            max_tokens=args.max_tokens, ranks=args.devices, token_budget=args.token_budget,
                            router_host=args.router_host, router_port=args.router_port,
                            save_freq=args.save_freq, disable_thinking=args.disable_thinking,
                            max_turns=args.max_turns)
            finally:
                trainer._shutdown_dump_executor()

    with initialize_config_dir(config_dir=str(Path(verl.trainer.__file__).parent / "config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=[
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.actor.use_dynamic_bsz=False",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.rollout_tp}",
            *args.overrides,
        ])
    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "npu"
    override_keys = {item.lstrip("+~").split("=", 1)[0] for item in args.overrides}
    with open_dict(config):
        config.trainer.device = device
        if device == "npu":
            if "actor_rollout_ref.actor.use_torch_compile" not in override_keys:
                config.actor_rollout_ref.actor.use_torch_compile = False
            if "actor_rollout_ref.rollout.enforce_eager" not in override_keys:
                config.actor_rollout_ref.rollout.enforce_eager = True
        config.trainer.nnodes = 1
        config.trainer.n_gpus_per_node = args.devices
        config.trainer.total_training_steps = args.steps
        config.trainer.default_local_dir = str(args.out.resolve())
        config.trainer.default_hdfs_dir = None
        config.data.train_batch_size = 1
        config.algorithm.adv_estimator = "grpo"
        config.algorithm.use_kl_in_reward = False
        config.reward.reward_model.enable = False
        config.critic.enable = False
        config.transfer_queue.enable = False
        actor = config.actor_rollout_ref.actor
        actor.strategy = "fsdp2"
        actor.ulysses_sequence_parallel_size = 1
        actor.ppo_mini_batch_size = args.devices
        actor.ppo_epochs = 1
        if "actor_rollout_ref.actor.use_kl_loss" not in override_keys:
            actor.use_kl_loss = False
        actor.entropy_coeff = 0.0
        actor.optim.lr = args.lr
        actor.optim.weight_decay = 0.1
        actor.optim.betas = [0.9, 0.98]
        actor.optim.clip_grad = 1.0
        actor.policy_loss.loss_mode = "rewind_dppo_tv"
        actor.clip_ratio = 0.1
        actor.loss_agg_mode = "seq-mean-token-mean"
        config.actor_rollout_ref.model.path = args.model
        config.actor_rollout_ref.model.external_lib = "autoenvscaling.training.verl.dppo"
        config.actor_rollout_ref.rollout.name = args.rollout
        config.actor_rollout_ref.rollout.n = 1
        config.actor_rollout_ref.rollout.skip_tokenizer_init = False
        config.actor_rollout_ref.rollout.max_model_len = args.max_tokens
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=RewindTaskRunner)


if __name__ == "__main__":
    raise SystemExit(main())
