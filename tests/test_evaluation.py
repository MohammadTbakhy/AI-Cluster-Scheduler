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
