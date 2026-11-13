"""Named, reproducible simulator configurations.

A scenario is just a set of ``ClusterEnv`` keyword arguments. Using the same
scenario name (and the same seeds) always builds the same experiment, which makes
results easy to compare and to quote in the report.

    env = make_env("online")
    env = make_env("online", n_gpus=4)      # override single arguments
    train_seeds, test_seeds = split_seeds(n_train=100, n_test=20)
"""

from __future__ import annotations

from sim_env.cluster_env import ClusterEnv
from sim_env.constants import JOB_TYPE_GPU_HEAVY, MACHINE_CPU

# name -> (one-line description, ClusterEnv keyword arguments)
SCENARIOS: dict[str, tuple[str, dict]] = {
    "default": (
        "Original setup: 10 random jobs at time 0, no arrivals, same speed on every machine.",
        {},
    ),
    "high_load": (
        "30 jobs at time 0: the queue is much longer than the 10 visible slots.",
        {"n_initial_jobs": 30},
    ),
    "gpu_bottleneck": (
        "80% of the jobs are GPU-heavy but only 2 GPUs exist: the GPUs are the scarce resource.",
        {"n_initial_jobs": 20, "gpu_heavy_prob": 0.8},
    ),
    "slow_misallocation": (
        "A GPU-heavy job runs 3x slower on a CPU, so a bad placement is physically costly.",
        {"runtime_factors": {(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 3.0}},
    ),
    "online": (
        "5 jobs at time 0, then about 0.7 new jobs per step (30 in total) keep arriving.",
        {"n_initial_jobs": 5, "arrival_rate": 0.7, "max_arrivals": 30},
    ),
    "realistic": (
        "Online arrivals, heavy-tailed runtimes (1-40), 60% GPU-heavy, slow misallocation.",
        {
            "n_initial_jobs": 5,
            "arrival_rate": 0.7,
            "max_arrivals": 30,
            "max_job_time": 40,
            "max_exec_time": 150.0,  # slowest job: 40 * 3 = 120 steps
            "runtime_distribution": "lognormal",
            "gpu_heavy_prob": 0.6,
            "runtime_factors": {(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 3.0},
        },
    ),
}


def scenario_kwargs(name: str) -> dict:
    """A copy of the ClusterEnv arguments of scenario ``name``."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Choose from: {sorted(SCENARIOS)}.")
    _, kwargs = SCENARIOS[name]
    return {
        key: dict(value) if isinstance(value, dict) else value for key, value in kwargs.items()
    }


def make_env(name: str = "default", **overrides) -> ClusterEnv:
    """Build ``ClusterEnv`` for scenario ``name``; ``overrides`` win over the preset."""
    return ClusterEnv(**{**scenario_kwargs(name), **overrides})


def split_seeds(
    n_train: int, n_test: int, test_offset: int = 1_000_000
) -> tuple[list[int], list[int]]:
    """Disjoint seed lists: train = 0..n_train-1, test starts at ``test_offset``.

    Train the agent only on the train seeds and report results on the test seeds,
    so the agent is judged on episodes it has never seen.
    """
    if n_train < 0 or n_test < 0:
        raise ValueError("n_train and n_test must be >= 0.")
    if n_train > test_offset:
        raise ValueError("test_offset must be larger than n_train so the lists stay disjoint.")
    return list(range(n_train)), list(range(test_offset, test_offset + n_test))
