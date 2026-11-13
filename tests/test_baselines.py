"""Tests for the FIFO, SJF, Greedy, and EASY Backfilling baseline policies."""

import numpy as np
import pytest

from agents import EASYBackfillPolicy, FIFOPolicy, GreedyPolicy, SJFPolicy
from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY as C,
    JOB_TYPE_GPU_HEAVY as G,
    MAX_QUEUE_OBSERVE,
    ClusterEnv,
)
from utils.evaluation import run_episode

ALL_POLICIES = [FIFOPolicy, SJFPolicy, GreedyPolicy, EASYBackfillPolicy]
SEEDS = range(20)


def make_obs(busy, jobs, ttc=None):
    """Build an observation by hand. ``jobs`` is a list of (type, exec_time)."""
    job_type = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.int64)
    exec_time = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.float32)
    for i, (t, e) in enumerate(jobs):
        job_type[i] = t
        exec_time[i] = e
    if ttc is None:
        ttc_arr = np.zeros(len(busy), dtype=np.float32)
    else:
        ttc_arr = np.array(ttc, dtype=np.float32)
    return {
        "machine_busy": np.array(busy, dtype=np.int8),
        "machine_time_to_completion": ttc_arr,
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


# ----- EASY Backfilling specific tests -------------------------------------


def test_easy_schedules_hol_when_compatible_machine_is_free(env):
    # HOL is CPU-heavy; CPU 0 is free -> schedule HOL on CPU 0
    obs = make_obs([0, 1, 1, 1, 0, 0], [(C, 5), (G, 2)])
    assert env.decode_action(EASYBackfillPolicy(env).select_action(obs)) == (0, 0)


def test_easy_backfills_job_of_different_type_without_delaying_hol(env):
    # HOL is GPU-heavy, all GPUs are busy (machines 4,5 TTC=3,6).
    # CPUs 0-3 are free. Job 1 is CPU-heavy.
    # EASY should reserve GPU for Job 0 and backfill Job 1 onto CPU 0.
    obs = make_obs(
        busy=[0, 0, 0, 0, 1, 1],
        jobs=[(G, 8), (C, 4)],
        ttc=[0, 0, 0, 0, 3, 6],
    )
    assert env.decode_action(EASYBackfillPolicy(env).select_action(obs)) == (1, 0)


def test_easy_waits_when_no_backfill_candidate_matches_free_machines(env):
    # HOL is GPU-heavy, all GPUs busy.
    # CPUs are free, but ALL queued jobs are GPU-heavy.
    # EASY should WAIT rather than misallocating on a CPU.
    obs = make_obs(
        busy=[0, 0, 0, 0, 1, 1],
        jobs=[(G, 8), (G, 4)],
        ttc=[0, 0, 0, 0, 3, 6],
    )
    assert EASYBackfillPolicy(env).select_action(obs) == env.wait_action


def test_easy_never_misallocates(env):
    policy = EASYBackfillPolicy(env)
    for seed in SEEDS:
        assert run_episode(env, policy, seed, n_jobs=30)["misallocations"] == 0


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


def test_out_of_bounds_action_marked_invalid(env):
    env.reset(seed=0)
    # Action below 0
    _, _, _, _, info_neg = env.step(-1)
    assert info_neg["invalid_action"] is True
    # Action above wait_action
    _, _, _, _, info_high = env.step(env.wait_action + 1)
    assert info_high["invalid_action"] is True
    # Explicit valid WAIT
    _, _, _, _, info_wait = env.step(env.wait_action)
    assert info_wait["invalid_action"] is False


def test_reset_options_n_jobs_validation(env):
    with pytest.raises(ValueError, match="n_jobs in options must be at least 1"):
        env.reset(options={"n_jobs": 0})
    with pytest.raises(ValueError, match="n_jobs in options must be at least 1"):
        env.reset(options={"n_jobs": -3})


# ----- Shared compatibility helper (BasePolicy) -----------------------------


def test_compatibility_helper_lives_in_base_policy():
    from agents.base_policy import BasePolicy

    assert "_compatible" not in GreedyPolicy.__dict__
    assert "_compatible" not in EASYBackfillPolicy.__dict__
    assert GreedyPolicy._compatible is BasePolicy._compatible


def test_compatible_matches_preferred_machine_type(env):
    policy = GreedyPolicy(env)  # machines 0-3 CPUs, 4-5 GPUs
    assert policy.unplaceable_types == set()
    assert policy._compatible(C, 0) and not policy._compatible(C, 4)
    assert policy._compatible(G, 5) and not policy._compatible(G, 3)


def test_job_type_without_its_machine_type_is_compatible_with_any_machine():
    env = ClusterEnv(n_cpus=2, n_gpus=0)
    policy = EASYBackfillPolicy(env)
    assert policy.unplaceable_types == {G}
    assert policy._compatible(G, 0) and policy._compatible(G, 1)
