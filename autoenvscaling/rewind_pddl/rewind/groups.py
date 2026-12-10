"""Convert whole-rollout binary rewards into independent, per-turn RL rows."""

from statistics import fmean

from autoenvscaling.trajectories.export import RLGroup, RLSample


def task_id_from_group(group_id: str) -> str:
    return group_id.rsplit("@k", 1)[0]


def make_group(task_id, k, step, trials) -> RLGroup | None:
    scored = [trial for trial in trials if trial.reward is not None]
    if any(trial.task_id != task_id or trial.k != k for trial in scored):
        raise ValueError("One group must contain one PDDL task and one starting point")
    rewards = [trial.reward for trial in scored]
    if len(set(rewards)) < 2:
        return None
    baseline = fmean(rewards)
    samples = [
        RLSample(trial.trajectory_id, trial.reward, trial.reward - baseline, turn["messages"],
                 metadata={"trajectory_id": trial.trajectory_id, "turn": index, "k": k})
        for trial in scored for index, turn in enumerate(trial.turns)
    ]
    return RLGroup(f"{task_id}@k{k}@s{step}", "solver", rewards, samples) if samples else None
