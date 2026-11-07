"""Run a policy on ClusterEnv and collect evaluation metrics."""

from __future__ import annotations


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_episode(env, policy, seed: int, n_jobs: int | None = None) -> dict:
    """Run one full episode and return its metrics.

    Waiting and turnaround times come from the env's per-job records
    (``env.job_records()``), so they stay exact when jobs arrive during the
    episode. For a job that never started, the wait is counted up to the end
    of the episode.

    Metrics, all in simulation time units:
    - ``avg_wait``: mean of (start_time - arrival_time) over all jobs.
    - ``avg_turnaround``: mean of (finish_time - arrival_time) over finished jobs.
    - ``avg_slowdown``: mean of turnaround / run_time over finished jobs
      (1.0 means the job never waited).
    """
    options = {"n_jobs": n_jobs} if n_jobs is not None else None
    obs, info = env.reset(seed=seed, options=options)
    policy.reset()

    total_reward = 0.0
    misallocations = 0
    invalid_actions = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        misallocations += int(info["misallocated"])
        invalid_actions += int(info["invalid_action"])

    end_time = info["sim_time"]
    records = env.job_records()
    waits = [
        (j["start_time"] if j["start_time"] is not None else end_time) - j["arrival_time"]
        for j in records
    ]
    finished = [j for j in records if j["finish_time"] is not None]
    turnarounds = [j["finish_time"] - j["arrival_time"] for j in finished]
    slowdowns = [(j["finish_time"] - j["arrival_time"]) / j["run_time"] for j in finished]

    return {
        "seed": seed,
        "total_reward": total_reward,
        "makespan": end_time,
        "avg_wait": _mean(waits),
        "avg_turnaround": _mean(turnarounds),
        "avg_slowdown": _mean(slowdowns),
        "misallocations": misallocations,
        "invalid_actions": invalid_actions,
        "jobs_total": len(records),
        "jobs_completed": info["jobs_completed"],
        "terminated": terminated,
    }
