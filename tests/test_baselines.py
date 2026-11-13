"""Tests for the FIFO, SJF, Greedy, SmartGreedy and EASY Backfilling baseline policies."""

import numpy as np
import pytest

from agents import EASYBackfillPolicy, FIFOPolicy, GreedyPolicy, SJFPolicy, SmartGreedyPolicy
from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY as C,
    JOB_TYPE_GPU_HEAVY as G,
    MACHINE_CPU,
    MAX_QUEUE_OBSERVE,
    ClusterEnv,
)
from utils.evaluation import run_episode

ALL_POLICIES = [FIFOPolicy, SJFPolicy, GreedyPolicy, SmartGreedyPolicy, EASYBackfillPolicy]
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


# ----- SmartGreedy (cost-aware fallback) -------------------------------------


@pytest.fixture
def slow_env():
    # GPU-heavy jobs run 3x slower on a CPU; machines 0-3 CPUs, 4-5 GPUs.
    return ClusterEnv(runtime_factors={(G, MACHINE_CPU): 3.0})


def test_smart_greedy_reads_the_slowdown_from_the_env(slow_env):
    policy = SmartGreedyPolicy(slow_env)
    assert (policy.cpu_factor, policy.gpu_factor) == (3.0, 1.0)
    assert policy.gpu_indices == [4, 5]


def test_smart_greedy_behaves_like_greedy_when_a_matching_pair_exists(slow_env):
    # CPU-heavy job 1 fits idle CPU 0, so no fallback is considered.
    obs = make_obs([0, 1, 1, 1, 1, 1], [(G, 1), (C, 6)], ttc=[0, 5, 5, 5, 20, 20])
    action = SmartGreedyPolicy(slow_env).select_action(obs)
    assert action == GreedyPolicy(slow_env).select_action(obs)
    assert slow_env.decode_action(action) == (1, 0)


def test_smart_greedy_uses_cpu_when_gpu_wait_is_longer_than_slowdown(slow_env):
    # GPUs free in 10 steps. Job exec 2: CPU finishes at +6, GPU at +10+2=12.
    obs = make_obs([1, 0, 0, 0, 1, 1], [(G, 2)], ttc=[4, 0, 0, 0, 10, 15])
    assert slow_env.decode_action(SmartGreedyPolicy(slow_env).select_action(obs)) == (0, 1)
    assert GreedyPolicy(slow_env).select_action(obs) == slow_env.wait_action


def test_smart_greedy_waits_when_gpu_frees_up_soon(slow_env):
    # GPU free in 3 steps. Job exec 4: CPU +12 vs GPU +3+4=7 -> wait.
    obs = make_obs([0, 0, 0, 0, 1, 1], [(G, 4)], ttc=[0, 0, 0, 0, 3, 9])
    assert SmartGreedyPolicy(slow_env).select_action(obs) == slow_env.wait_action


def test_smart_greedy_waits_on_a_tie(slow_env):
    # Job exec 3: CPU +9 vs GPU +6+3=9 -> equal, keep the CPU free and wait.
    obs = make_obs([0, 0, 0, 0, 1, 1], [(G, 3)], ttc=[0, 0, 0, 0, 6, 8])
    assert SmartGreedyPolicy(slow_env).select_action(obs) == slow_env.wait_action


def test_smart_greedy_falls_back_with_the_shortest_gpu_job(slow_env):
    # Exec 8: CPU +24 vs GPU +20 (no); exec 1: CPU +3 vs GPU +13 (yes).
    obs = make_obs([0, 0, 0, 0, 1, 1], [(G, 8), (G, 1)], ttc=[0, 0, 0, 0, 12, 14])
    assert slow_env.decode_action(SmartGreedyPolicy(slow_env).select_action(obs)) == (1, 0)


def test_smart_greedy_without_slowdown_takes_any_idle_cpu(env):
    # Factor 1.0: the CPU is never slower, so waiting for a GPU never pays off.
    obs = make_obs([0, 0, 0, 0, 1, 1], [(G, 5)], ttc=[0, 0, 0, 0, 1, 1])
    assert env.decode_action(SmartGreedyPolicy(env).select_action(obs)) == (0, 0)


def test_smart_greedy_finishes_on_cpu_only_and_gpu_only_clusters():
    for n_cpus, n_gpus in ((2, 0), (0, 2)):
        env = ClusterEnv(n_cpus=n_cpus, n_gpus=n_gpus)
        result = run_episode(env, SmartGreedyPolicy(env), seed=0)
        assert result["terminated"] and result["invalid_actions"] == 0


def test_smart_greedy_counts_the_gpu_queue_ahead_of_a_job(slow_env):
    # Both GPUs free in 2 steps; GPU-heavy jobs of exec 3 (on a CPU: +9).
    # GPU finish estimates in order: 2+3=5, 2+3=5, 5+3=8, 5+3=8, 8+3=11, so
    # only a 5th job would finish sooner on the CPU (+9 < +11).
    obs = make_obs([0, 0, 0, 0, 1, 1], [(G, 3)] * 4, ttc=[0, 0, 0, 0, 2, 2])
    policy = SmartGreedyPolicy(slow_env)
    assert policy._gpu_finish_estimates(obs, [0, 1, 2, 3]) == [5.0, 5.0, 8.0, 8.0]
    obs5 = make_obs([0, 0, 0, 0, 1, 1], [(G, 3)] * 5, ttc=[0, 0, 0, 0, 2, 2])
    assert policy._gpu_finish_estimates(obs5, [0, 1, 2, 3, 4]) == [5.0, 5.0, 8.0, 8.0, 11.0]
    assert slow_env.decode_action(policy.select_action(obs5)) == (4, 0)
    # With only four jobs nobody waits past +8 < +9, so it waits.
    assert policy.select_action(obs) == slow_env.wait_action


def _estimated_gpu_finish(obs, job, gpu_factor=1.0):
    """Independent re-implementation of SmartGreedy's GPU finish estimate."""
    gpu_jobs = sorted(
        (j for j in range(MAX_QUEUE_OBSERVE) if obs["job_type"][j] == G),
        key=lambda j: obs["job_exec_time"][j],
    )
    free = sorted(float(t) for t in obs["machine_time_to_completion"][4:])
    for j in gpu_jobs:
        finish = free.pop(0) + max(1, np.ceil(obs["job_exec_time"][j] * gpu_factor))
        if j == job:
            return finish
        free = sorted(free + [finish])
    raise AssertionError("job is not GPU-heavy")


def test_smart_greedy_misallocates_only_when_it_finishes_the_job_sooner(slow_env):
    # Over whole episodes, every GPU-heavy job SmartGreedy put on a CPU must
    # have an estimated finish on the CPU earlier than its GPU estimate.
    policy = SmartGreedyPolicy(slow_env)
    checked = 0
    for seed in SEEDS:
        obs, _ = slow_env.reset(seed=seed, options={"n_jobs": 30})
        policy.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy.select_action(obs)
            job, machine = slow_env.decode_action(action)
            if job is not None and obs["job_type"][job] == G and machine < 4:
                cpu_finish = np.ceil(float(obs["job_exec_time"][job]) * 3.0)
                assert cpu_finish < _estimated_gpu_finish(obs, job)
                checked += 1
            obs, _, terminated, truncated, _ = slow_env.step(action)
        assert terminated
    assert checked > 0  # the fallback was actually exercised


def test_smart_greedy_beats_greedy_when_gpus_are_the_bottleneck():
    # 80% GPU-heavy jobs, 2 GPUs, 3x CPU slowdown: moving some jobs to idle
    # CPUs must lower the average waiting time over the same seeds.
    env = ClusterEnv(n_initial_jobs=20, gpu_heavy_prob=0.8, runtime_factors={(G, MACHINE_CPU): 3.0})
    greedy = [run_episode(env, GreedyPolicy(env), seed)["avg_wait"] for seed in SEEDS]
    smart = [run_episode(env, SmartGreedyPolicy(env), seed)["avg_wait"] for seed in SEEDS]
    assert sum(smart) < sum(greedy)


# ----- EASY == type-aware FIFO for single-machine jobs ---------------------


def _type_aware_fifo_action(policy, obs):
    """Oldest visible job that has an idle compatible machine, on the first such machine."""
    for job in policy._visible_jobs(obs):
        for machine in policy._free_machines(obs):
            if policy._compatible(int(obs["job_type"][job]), machine):
                return policy._encode(job, machine)
    return policy.wait_action


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"n_initial_jobs": 30},
        {"n_initial_jobs": 5, "arrival_rate": 0.7, "max_arrivals": 30},
        {"n_initial_jobs": 20, "gpu_heavy_prob": 0.8, "runtime_factors": {(G, MACHINE_CPU): 3.0}},
        {"n_cpus": 3, "n_gpus": 0},
    ],
)
def test_easy_equals_type_aware_fifo_for_single_machine_jobs(kwargs):
    # Documented in EASYBackfillPolicy's docstring: with 1-machine jobs the
    # reservation never blocks anything, so EASY picks the same action as a
    # type-aware FIFO at every single step.
    env = ClusterEnv(**kwargs)
    policy = EASYBackfillPolicy(env)
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        policy.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy.select_action(obs)
            assert action == _type_aware_fifo_action(policy, obs)
            obs, _, terminated, truncated, _ = env.step(action)
