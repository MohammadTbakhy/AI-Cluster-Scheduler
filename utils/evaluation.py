"""Run a policy on ClusterEnv and collect evaluation metrics."""

from __future__ import annotations


def run_episode(env, policy, seed: int, n_jobs: int | None = None) -> dict:
    """Run one full episode and return its metrics.

    Average waiting time is computed without changing the env: after every
    step, each job still in the queue has waited one more time unit, so the
    total waiting time is the sum of ``info["queue_length"]`` over all steps.
    A job's waiting time is the time from reset until it starts running.
    """
    options = {"n_jobs": n_jobs} if n_jobs is not None else None
    obs, info = env.reset(seed=seed, options=options)
    policy.reset()
    total_jobs = info["queue_length"]

    total_reward = 0.0
    total_wait = 0.0
    misallocations = 0
    invalid_actions = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        total_wait += info["queue_length"]
        misallocations += int(info["misallocated"])
        invalid_actions += int(info["invalid_action"])

    return {
        "seed": seed,
        "total_reward": total_reward,
        "makespan": info["sim_time"],
        "avg_wait": (total_wait / total_jobs) if total_jobs > 0 else 0.0,
        "misallocations": misallocations,
        "invalid_actions": invalid_actions,
        "jobs_completed": info["jobs_completed"],
        "terminated": terminated,
    }
