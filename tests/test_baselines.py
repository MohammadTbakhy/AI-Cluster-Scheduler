"""Tests for the FIFO, SJF and Greedy baseline policies."""

import numpy as np
import pytest

from agents import FIFOPolicy, GreedyPolicy, SJFPolicy
from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY as C,
    JOB_TYPE_GPU_HEAVY as G,
    MAX_QUEUE_OBSERVE,
    ClusterEnv,
)
from utils.evaluation import run_episode

ALL_POLICIES = [FIFOPolicy, SJFPolicy, GreedyPolicy]
SEEDS = range(20)


def make_obs(busy, jobs):
    """Build an observation by hand. ``jobs`` is a list of (type, exec_time)."""
    job_type = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.int64)
    exec_time = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.float32)
    for i, (t, e) in enumerate(jobs):
        job_type[i] = t
        exec_time[i] = e
    return {
        "machine_busy": np.array(busy, dtype=np.int8),
        "machine_time_to_completion": np.zeros(len(busy), dtype=np.float32),
        "job_exec_time": exec_time,
        "job_type": job_type,
        "job_wait_time": np.zeros(MAX_QUEUE_OBSERVE, dtype=np.float32),
    }


@pytest.fixture
def env():
    # Default cluster: machines 0-3 are CPUs, 4-5 are GPUs.
    return ClusterEnv()


# ----- Hand-built observations ---------------------------------------------


@pytest.mark.parametrize("policy_cls", ALL_POLICIES)
def test_wait_when_queue_empty(env, policy_cls):
    obs = make_obs([0] * 6, [])
    assert policy_cls(env).select_action(obs) == env.wait_action


@pytest.mark.parametrize("policy_cls", ALL_POLICIES)
def test_wait_when_all_machines_busy(env, policy_cls):
    obs = make_obs([1] * 6, [(C, 3), (G, 2)])
    assert policy_cls(env).select_action(obs) == env.wait_action


def test_fifo_takes_first_job_on_first_free_machine(env):
    obs = make_obs([1, 0, 0, 1, 0, 0], [(G, 9), (C, 1)])
    # Job 0 on machine 1, even though it is GPU-heavy (FIFO is type-blind).
    assert env.decode_action(FIFOPolicy(env).select_action(obs)) == (0, 1)


def test_sjf_takes_shortest_job(env):
    obs = make_obs([0] * 6, [(C, 5), (G, 2), (C, 7)])
    assert env.decode_action(SJFPolicy(env).select_action(obs)) == (1, 0)


def test_sjf_tie_goes_to_oldest_job(env):
    obs = make_obs([0] * 6, [(C, 5), (G, 2), (C, 2)])
    assert env.decode_action(SJFPolicy(env).select_action(obs)) == (1, 0)


def test_greedy_puts_gpu_job_on_gpu_even_if_cpu_is_free(env):
    obs = make_obs([0] * 6, [(G, 4)])
    assert env.decode_action(GreedyPolicy(env).select_action(obs)) == (0, 4)


def test_greedy_puts_cpu_job_on_cpu(env):
    obs = make_obs([1, 1, 0, 0, 0, 0], [(C, 4)])
    assert env.decode_action(GreedyPolicy(env).select_action(obs)) == (0, 2)


def test_greedy_shortest_matching_job_first(env):
    # Only a GPU is free: the short CPU job is skipped, shortest GPU job wins.
    obs = make_obs([1, 1, 1, 1, 1, 0], [(C, 1), (G, 6), (G, 3), (G, 3)])
    assert env.decode_action(GreedyPolicy(env).select_action(obs)) == (2, 5)


def test_greedy_waits_instead_of_misallocating(env):
    # Only CPUs are free and every job is GPU-heavy.
    obs = make_obs([0, 0, 0, 0, 1, 1], [(G, 2), (G, 5)])
    assert GreedyPolicy(env).select_action(obs) == env.wait_action


def test_greedy_uses_cpu_when_cluster_has_no_gpu():
    env = ClusterEnv(n_cpus=2, n_gpus=0)
    obs = make_obs([0, 0], [(G, 5)])
    assert env.decode_action(GreedyPolicy(env).select_action(obs)) == (0, 0)


# ----- Full episodes -------------------------------------------------------


@pytest.mark.parametrize("policy_cls", ALL_POLICIES)
def test_full_episodes_are_valid_and_finish(env, policy_cls):
    policy = policy_cls(env)
    for seed in SEEDS:
        result = run_episode(env, policy, seed)
        assert result["invalid_actions"] == 0
        assert result["terminated"]
        assert result["jobs_completed"] == env.n_initial_jobs


@pytest.mark.parametrize("policy_cls", [FIFOPolicy, SJFPolicy])
def test_type_blind_policies_never_wait_when_assignment_possible(env, policy_cls):
    policy = policy_cls(env)
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            can_assign = obs["machine_busy"].min() == 0 and obs["job_type"][0] != 0
            action = policy.select_action(obs)
            assert (action != env.wait_action) == can_assign
            obs, _, terminated, truncated, _ = env.step(action)


def test_greedy_never_misallocates(env):
    policy = GreedyPolicy(env)
    for seed in SEEDS:
        assert run_episode(env, policy, seed, n_jobs=30)["misallocations"] == 0


def test_greedy_finishes_on_gpu_only_cluster():
    env = ClusterEnv(n_cpus=0, n_gpus=2)
    result = run_episode(env, GreedyPolicy(env), seed=0)
    assert result["terminated"] and result["invalid_actions"] == 0


def test_policies_read_only_the_observation(env):
    # Decisions must not depend on env internals: same obs -> same action,
    # whatever the env's hidden queue contains.
    obs = make_obs([0] * 6, [(G, 3), (C, 1)])
    for policy_cls in ALL_POLICIES:
        env.reset(seed=1)
        first = policy_cls(env).select_action(obs)
        env.reset(seed=2, options={"n_jobs": 1})
        assert policy_cls(env).select_action(obs) == first
