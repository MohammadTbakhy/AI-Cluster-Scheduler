"""Run a policy on ClusterEnv and collect evaluation metrics."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from sim_env.constants import MACHINE_CPU, MACHINE_GPU

# Numeric per-episode metrics that evaluate_policy summarizes.
METRIC_KEYS = (
    "total_reward",
    "makespan",
    "avg_wait",
    "avg_turnaround",
    "avg_slowdown",
    "cpu_utilization",
    "gpu_utilization",
    "misallocations",
    "invalid_actions",
    "jobs_total",
    "jobs_completed",
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _utilization(records: list[dict], machine_types, machine_type: int, end_time: int) -> float:
    """Fraction of the available machine-time that machines of ``machine_type`` were busy.

    busy time of a job = (finish_time, or end_time if still running) - start_time
    utilization        = total busy time / (end_time * number of such machines)

    Returns 0.0 when the cluster has no machine of that type or no time passed.
    """
    n_machines = sum(1 for t in machine_types if int(t) == machine_type)
    if n_machines == 0 or end_time <= 0:
        return 0.0
    busy = sum(
        (j["finish_time"] if j["finish_time"] is not None else end_time) - j["start_time"]
        for j in records
        if j["start_time"] is not None and int(machine_types[j["machine"]]) == machine_type
    )
    return busy / (end_time * n_machines)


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
    - ``cpu_utilization`` / ``gpu_utilization``: fraction of the episode
      (``makespan`` x number of CPUs / GPUs) during which those machines were
      running a job, in [0, 1]; 0.0 if the cluster has no machine of that type.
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
        "cpu_utilization": _utilization(records, env.machine_types, MACHINE_CPU, end_time),
        "gpu_utilization": _utilization(records, env.machine_types, MACHINE_GPU, end_time),
        "misallocations": misallocations,
        "invalid_actions": invalid_actions,
        "jobs_total": len(records),
        "jobs_completed": info["jobs_completed"],
        "terminated": terminated,
    }


def summarize(values: list[float]) -> dict:
    """Mean, sample standard deviation and 95% confidence half-width of ``values``.

    The confidence interval is ``mean +/- ci95`` using the normal approximation
    (1.96 * std / sqrt(n)). With a single value std and ci95 are 0.
    """
    n = len(values)
    if n == 0:
        raise ValueError("Cannot summarize an empty list.")
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": 1.96 * std / math.sqrt(n) if n > 1 else 0.0}


def evaluate_policy(env, policy, seeds: list[int], n_jobs: int | None = None) -> dict:
    """Run ``policy`` once per seed and summarize every metric.

    Returns ``{"policy": name, "n_episodes": n, "episodes": [per-episode dicts],
    "summary": {metric: {"mean", "std", "ci95"}}, "all_terminated": bool}``.
    """
    if not seeds:
        raise ValueError("Need at least one seed.")
    episodes = [run_episode(env, policy, seed, n_jobs=n_jobs) for seed in seeds]
    return {
        "policy": policy.name,
        "n_episodes": len(episodes),
        "episodes": episodes,
        "summary": {key: summarize([ep[key] for ep in episodes]) for key in METRIC_KEYS},
        "all_terminated": all(ep["terminated"] for ep in episodes),
    }


def export_results(results: list[dict], path: str | Path, meta: dict | None = None) -> None:
    """Write ``evaluate_policy`` results to ``path`` (``.csv`` or ``.json``).

    - ``.csv``: one row per (policy, episode).
    - ``.json``: ``meta`` plus, for every policy, its summary and its episodes.
    """
    path = Path(path)
    if path.suffix == ".csv":
        columns = ["policy", "seed", *METRIC_KEYS, "terminated"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for result in results:
                for episode in result["episodes"]:
                    writer.writerow({"policy": result["policy"], **episode})
    elif path.suffix == ".json":
        payload = {"meta": meta or {}, "policies": {r["policy"]: r for r in results}}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        raise ValueError("Output file must end with .csv or .json.")
