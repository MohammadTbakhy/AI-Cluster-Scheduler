"""Tests for the evaluation metrics in utils/evaluation.py."""

from agents import EASYBackfillPolicy, FIFOPolicy, GreedyPolicy, SJFPolicy
from sim_env.cluster_env import (
    COMPLETION_REWARD,
    MISALLOCATION_PENALTY,
    WAIT_PENALTY,
    ClusterEnv,
)
from utils.evaluation import run_episode


def test_total_wait_matches_wait_penalty_in_reward():
    # The reward is: WAIT_PENALTY * waiting jobs + COMPLETION_REWARD * finished
    # + MISALLOCATION_PENALTY * misallocations. Removing the other two terms
    # must give back exactly the total waiting time we measured.
    env = ClusterEnv()
    for policy_cls in (FIFOPolicy, SJFPolicy, GreedyPolicy, EASYBackfillPolicy):
        for seed in range(5):
            r = run_episode(env, policy_cls(env), seed)
            wait_part = (
                r["total_reward"]
                - COMPLETION_REWARD * r["jobs_completed"]
                - MISALLOCATION_PENALTY * r["misallocations"]
            )
            total_wait = r["avg_wait"] * env.n_initial_jobs
            assert abs(wait_part - WAIT_PENALTY * total_wait) < 1e-6


def test_single_machine_hand_computed_case():
    # One CPU, two jobs. FIFO starts job A at t=0, job B when A finishes.
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    obs, _ = env.reset(seed=0, options={"n_jobs": 2})
    first = float(obs["job_exec_time"][0])
    second = float(obs["job_exec_time"][1])

    r = run_episode(env, FIFOPolicy(env), seed=0, n_jobs=2)
    # Job A waits 0. Job B waits until A finishes (t = first).
    assert r["avg_wait"] == (0 + first) / 2
    assert r["makespan"] == first + second


def test_evaluation_handles_empty_queue_safely():
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    # Testing that avg_wait calculation doesn't throw ZeroDivisionError
    r = run_episode(env, FIFOPolicy(env), seed=0, n_jobs=1)
    assert r["avg_wait"] == 0.0


def test_turnaround_and_slowdown_single_machine():
    # Job A: waits 0, turnaround = first, slowdown 1.0.
    # Job B: waits `first`, turnaround = first + second.
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    obs, _ = env.reset(seed=0, options={"n_jobs": 2})
    first = float(obs["job_exec_time"][0])
    second = float(obs["job_exec_time"][1])

    r = run_episode(env, FIFOPolicy(env), seed=0, n_jobs=2)
    assert r["avg_turnaround"] == (first + (first + second)) / 2
    assert r["avg_slowdown"] == (1.0 + (first + second) / second) / 2
    assert r["jobs_total"] == r["jobs_completed"] == 2


def test_wait_matches_reward_with_online_arrivals():
    # Even when jobs arrive during the episode, the wait penalty in the reward
    # must equal the waiting time measured from the per-job records.
    env = ClusterEnv(arrival_rate=0.8, max_arrivals=12)
    for policy_cls in (FIFOPolicy, GreedyPolicy):
        for seed in range(5):
            r = run_episode(env, policy_cls(env), seed)
            assert r["terminated"]
            assert r["jobs_total"] == r["jobs_completed"] == env.n_initial_jobs + 12
            wait_part = (
                r["total_reward"]
                - COMPLETION_REWARD * r["jobs_completed"]
                - MISALLOCATION_PENALTY * r["misallocations"]
            )
            total_wait = r["avg_wait"] * r["jobs_total"]
            assert abs(wait_part - WAIT_PENALTY * total_wait) < 1e-6


# ----- CPU / GPU utilization ---------------------------------------------------


def test_utilization_single_cpu_is_always_busy():
    # One CPU running two jobs back to back: busy for the whole makespan.
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    r = run_episode(env, FIFOPolicy(env), seed=0, n_jobs=2)
    assert r["cpu_utilization"] == 1.0
    assert r["gpu_utilization"] == 0.0  # no GPU in this cluster


def test_utilization_one_job_on_two_cpus_is_one_half():
    env = ClusterEnv(n_cpus=2, n_gpus=0)
    r = run_episode(env, FIFOPolicy(env), seed=0, n_jobs=1)
    assert r["cpu_utilization"] == 0.5


def test_utilization_matches_a_step_by_step_busy_count():
    # Independent check: count, at every step, the machines that were busy
    # during that step (busy before the action, plus the one just assigned).
    import numpy as np

    from sim_env.cluster_env import JOB_TYPE_GPU_HEAVY, MACHINE_CPU

    env = ClusterEnv(
        n_initial_jobs=8, arrival_rate=0.5, max_arrivals=10,
        runtime_factors={(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 3.0},
    )
    for policy_cls in (FIFOPolicy, SJFPolicy, GreedyPolicy, EASYBackfillPolicy):
        for seed in range(5):
            policy = policy_cls(env)
            result = run_episode(env, policy, seed)

            obs, _ = env.reset(seed=seed)
            policy.reset()
            cpu_ticks = gpu_ticks = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = policy.select_action(obs)
                busy = obs["machine_busy"].astype(bool)
                _, machine = env.decode_action(action)
                obs, _, terminated, truncated, info = env.step(action)
                if info["assigned"]:
                    busy[machine] = True
                cpu_ticks += int(busy[: env.n_cpus].sum())
                gpu_ticks += int(busy[env.n_cpus :].sum())

            makespan = result["makespan"]
            assert np.isclose(result["cpu_utilization"], cpu_ticks / (makespan * env.n_cpus))
            assert np.isclose(result["gpu_utilization"], gpu_ticks / (makespan * env.n_gpus))
            assert 0.0 < result["cpu_utilization"] <= 1.0
            assert 0.0 < result["gpu_utilization"] <= 1.0
