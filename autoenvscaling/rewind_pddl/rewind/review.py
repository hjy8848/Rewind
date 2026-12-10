"""Pool reviews using existing training groups only."""

from autoenvscaling.rewind.training.staircase_pool import StaircaseTaskPool


def review(pool, *, mode: str, stale_groups: int, bottleneck=None):
    retired = []
    for entry in pool.active():
        state = pool.staircase[entry.task_id]
        if bottleneck is not None and state.bottleneck_id is not None:
            continue
        current = [row["mean"] for row in state.history
                   if row["k_used"] == state.k_star and row["is_primary_k"]]
        stale = len(current) >= stale_groups and all(mean == 0 for mean in current[-stale_groups:])
        if mode == "b1":
            done = len(current) >= 2 and all(mean > 0.75 for mean in current[-2:])
        else:
            done = state.k_star == 0 and state.mastered_zero
            stale = stale and StaircaseTaskPool.next_startable(state, state.k_star) is None
        if done or stale:
            pool.retire(entry.task_id)
            retired.append(entry.task_id)
    pool.promote()
    return retired
