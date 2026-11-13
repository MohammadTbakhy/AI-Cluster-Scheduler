"""Tests for the simulator itself (sim_env/cluster_env.py)."""

import numpy as np

from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY,
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
    MACHINE_GPU,
    ClusterEnv,
)


# ----- Action masking ---------------------------------------------------------


def test_action_mask_at_reset_allows_all_visible_jobs_on_all_machines():
    env = ClusterEnv()
    _, info = env.reset(seed=0)  # 10 jobs, 6 idle machines
    mask = info["action_mask"]
    assert mask.shape == (env.action_space.n,)
    assert mask.dtype == bool
    assert mask.all()


def test_action_mask_blocks_busy_machines_and_missing_jobs():
    env = ClusterEnv(n_cpus=2, n_gpus=0)
    env.reset(seed=0, options={"n_jobs": 1})
    # Put job 0 on machine 0: the queue is now empty and machine 0 is busy.
    _, _, _, _, info = env.step(0)  # action 0 = (job 0, machine 0)
    mask = info["action_mask"]
    assert mask[env.wait_action]
    assert mask.sum() == 1  # only WAIT: no job left to assign


def test_masked_actions_match_invalid_action_flag():
    # Every action the mask rejects must be reported invalid by step(), and
    # every action it allows must not be.
    env = ClusterEnv(n_cpus=2, n_gpus=1)
    env.reset(seed=3, options={"n_jobs": 4})
    env.step(0)  # occupy machine 0 so some assignments become invalid
    mask = env.action_masks()
    for action in range(env.action_space.n):
        probe = ClusterEnv(n_cpus=2, n_gpus=1)
        probe.reset(seed=3, options={"n_jobs": 4})
        probe.step(0)
        _, _, _, _, info = probe.step(action)
        assert info["invalid_action"] == (not mask[action])


def test_action_mask_wait_is_always_valid():
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    env.reset(seed=0, options={"n_jobs": 1})
    assert env.action_masks()[env.wait_action]


# ----- Per-job records --------------------------------------------------------


def test_records_have_exact_times_in_single_machine_case():
    # One CPU, FIFO-like: assign job 0 at t=0, then the other job once it is free.
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    obs, _ = env.reset(seed=0, options={"n_jobs": 2})
    first = int(obs["job_exec_time"][0])
    second = int(obs["job_exec_time"][1])

    terminated = truncated = False
    while not (terminated or truncated):
        free = obs["machine_busy"][0] == 0 and obs["job_type"][0] != 0
        obs, _, terminated, truncated, _ = env.step(0 if free else env.wait_action)

    a, b = env.job_records()
    assert (a["arrival_time"], a["start_time"], a["finish_time"]) == (0, 0, first)
    assert (b["arrival_time"], b["start_time"], b["finish_time"]) == (0, first, first + second)
    assert a["machine"] == b["machine"] == 0
    assert a["run_time"] == first and b["run_time"] == second
    assert [j["id"] for j in env.completed_jobs] == [0, 1]


def test_unstarted_jobs_have_no_start_or_finish():
    env = ClusterEnv(n_cpus=1, n_gpus=0)
    env.reset(seed=0, options={"n_jobs": 3})
    env.step(env.wait_action)
    for job in env.job_records():
        assert job["start_time"] is None and job["finish_time"] is None
        assert job["machine"] is None


def test_reset_clears_records():
    env = ClusterEnv()
    env.reset(seed=0)
    env.step(0)
    env.reset(seed=0)
    assert len(env.job_records()) == env.n_initial_jobs
    assert env.completed_jobs == []


# ----- Online job arrivals ----------------------------------------------------


def test_default_has_no_arrivals():
    env = ClusterEnv()
    env.reset(seed=0)
    for _ in range(30):
        env.step(env.wait_action)
    assert len(env.job_records()) == env.n_initial_jobs


def test_arrivals_are_capped_and_stamped_with_arrival_time():
    env = ClusterEnv(n_cpus=1, n_gpus=0, arrival_rate=2.0, max_arrivals=5)
    env.reset(seed=1, options={"n_jobs": 1})
    for _ in range(20):
        env.step(env.wait_action)
    records = env.job_records()
    assert len(records) == 1 + 5  # initial job + exactly max_arrivals
    assert all(r["arrival_time"] >= 1 for r in records[1:])
    assert [r["id"] for r in records] == list(range(6))


def test_arrivals_are_reproducible_with_the_same_seed():
    def arrivals(seed):
        env = ClusterEnv(arrival_rate=1.0, max_arrivals=8)
        env.reset(seed=seed)
        for _ in range(15):
            env.step(env.wait_action)
        return [(r["arrival_time"], r["exec_time"], r["job_type"]) for r in env.job_records()]

    assert arrivals(7) == arrivals(7)


def test_episode_does_not_end_while_arrivals_are_pending():
    # Tiny rate: the queue empties long before all arrivals have come.
    env = ClusterEnv(n_cpus=1, n_gpus=0, arrival_rate=0.05, max_arrivals=3)
    env.reset(seed=0, options={"n_jobs": 1})
    terminated = truncated = False
    while not (terminated or truncated):
        # Assign the first job whenever possible, otherwise wait.
        action = 0 if env.action_masks()[0] else env.wait_action
        _, _, terminated, truncated, _ = env.step(action)
    assert terminated and not truncated
    assert len(env.job_records()) == 4
    assert env.jobs_completed == 4


def test_arrival_parameters_are_validated():
    import pytest

    with pytest.raises(ValueError):
        ClusterEnv(arrival_rate=1.0)  # missing max_arrivals
    with pytest.raises(ValueError):
        ClusterEnv(arrival_rate=-1.0, max_arrivals=3)


# ----- Processor-dependent runtimes -------------------------------------------


def _run_first_job_on(env, machine_index, job_type):
    """Reset until the first queued job has ``job_type``, assign it, return its record."""
    for seed in range(200):
        obs, _ = env.reset(seed=seed, options={"n_jobs": 1})
        if obs["job_type"][0] == job_type:
            env.step(0 * env.n_machines + machine_index)
            return env.job_records()[0]
    raise AssertionError("no seed produced the wanted job type")


def test_default_runtime_equals_nominal_exec_time():
    env = ClusterEnv()
    record = _run_first_job_on(env, 0, JOB_TYPE_GPU_HEAVY)
    assert record["run_time"] == record["exec_time"]


def test_gpu_heavy_job_is_slower_on_cpu_and_faster_on_gpu():
    factors = {
        (JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 3.0,
        (JOB_TYPE_GPU_HEAVY, MACHINE_GPU): 0.5,
    }
    env = ClusterEnv(n_cpus=1, n_gpus=1, runtime_factors=factors)
    on_cpu = _run_first_job_on(env, 0, JOB_TYPE_GPU_HEAVY)
    assert on_cpu["run_time"] == on_cpu["exec_time"] * 3
    on_gpu = _run_first_job_on(env, 1, JOB_TYPE_GPU_HEAVY)
    assert on_gpu["run_time"] == max(1, -(-on_gpu["exec_time"] // 2))  # ceil(exec / 2)


def test_machine_stays_busy_for_the_actual_runtime():
    env = ClusterEnv(
        n_cpus=1, n_gpus=0, runtime_factors={(JOB_TYPE_CPU_HEAVY, MACHINE_CPU): 2.0}
    )
    record = _run_first_job_on(env, 0, JOB_TYPE_CPU_HEAVY)  # already took 1 step
    steps = 1
    while env._machine_busy[0]:
        env.step(env.wait_action)
        steps += 1
    assert steps == record["exec_time"] * 2


def test_runtime_factor_validation():
    import pytest

    with pytest.raises(ValueError):
        ClusterEnv(runtime_factors={(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 0.0})
    with pytest.raises(ValueError):
        ClusterEnv(runtime_factors={(9, MACHINE_CPU): 2.0})
    with pytest.raises(ValueError):  # 10 * 50 > max_exec_time (100)
        ClusterEnv(runtime_factors={(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 50.0})


# ----- Bidirectional misallocation --------------------------------------------


def _first_step_reward(env, job_type, machine_index):
    """Assign a first job of ``job_type`` to ``machine_index``; return (reward, info)."""
    for seed in range(200):
        obs, _ = env.reset(seed=seed, options={"n_jobs": 1})
        if obs["job_type"][0] == job_type:
            _, reward, _, _, info = env.step(machine_index)  # job 0 -> machine_index
            return reward, info
    raise AssertionError("no seed produced the wanted job type")


def test_wasted_gpu_is_flagged_but_free_by_default():
    env = ClusterEnv(n_cpus=1, n_gpus=1, min_job_time=2)
    reward, info = _first_step_reward(env, JOB_TYPE_CPU_HEAVY, 1)  # CPU-heavy on the GPU
    assert info["wasted_gpu"] and not info["misallocated"]
    assert reward == 0.0  # min_job_time=2: nothing finishes in step 1; queue empty, nothing finished yet, no penalty


def test_wasted_gpu_penalty_is_applied_only_to_cpu_heavy_on_gpu():
    env = ClusterEnv(n_cpus=1, n_gpus=1, min_job_time=2, wasted_gpu_penalty=-3.0)
    reward, _ = _first_step_reward(env, JOB_TYPE_CPU_HEAVY, 1)
    assert reward == -3.0
    reward, info = _first_step_reward(env, JOB_TYPE_CPU_HEAVY, 0)  # correct placement
    assert reward == 0.0 and not info["wasted_gpu"]
    reward, info = _first_step_reward(env, JOB_TYPE_GPU_HEAVY, 1)  # correct placement
    assert reward == 0.0 and not info["wasted_gpu"]


def test_wasted_gpu_penalty_must_be_non_positive():
    import pytest

    with pytest.raises(ValueError):
        ClusterEnv(wasted_gpu_penalty=2.0)


# ----- Observation: true queue length ----------------------------------------


def test_observation_reports_true_queue_length_beyond_visible_jobs():
    env = ClusterEnv(n_initial_jobs=25)
    obs, info = env.reset(seed=0)
    assert obs["queue_length"][0] == 25  # only 10 jobs are visible
    assert (obs["job_type"] != 0).sum() == 10
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(0)
    assert obs["queue_length"][0] == 24


def test_observation_stays_in_space_during_a_whole_episode():
    env = ClusterEnv(arrival_rate=1.0, max_arrivals=10)
    obs, _ = env.reset(seed=2)
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


# ----- Gymnasium compliance ---------------------------------------------------


def test_env_passes_gymnasium_check_env():
    from gymnasium.utils.env_checker import check_env

    check_env(ClusterEnv(), skip_render_check=True)
    check_env(ClusterEnv(arrival_rate=0.5, max_arrivals=5), skip_render_check=True)


def test_env_is_registered_with_gymnasium():
    import gymnasium as gym

    env = gym.make("ClusterScheduler-v0", n_cpus=2, n_gpus=1)
    obs, info = env.reset(seed=0)
    assert env.unwrapped.n_machines == 3
    assert env.observation_space.contains(obs)


def test_internal_remaining_time_is_not_clipped_by_observation_bounds():
    # max_exec_time is only the observation bound; the real remaining time of a
    # running job must stay exact even when it is larger than that bound.
    env = ClusterEnv(n_cpus=1, n_gpus=0, min_job_time=10, max_job_time=10, max_exec_time=10)
    env.reset(seed=0, options={"n_jobs": 1})
    obs, *_ = env.step(0)
    assert obs["machine_time_to_completion"][0] == 9.0
    assert env._machine_ttc[0] == 9.0


# ----- Configurable reward weights ---------------------------------------------


def test_default_reward_weights_are_the_module_constants():
    from sim_env.cluster_env import COMPLETION_REWARD, MISALLOCATION_PENALTY, WAIT_PENALTY

    env = ClusterEnv()
    assert env.wait_penalty == WAIT_PENALTY == -1.0
    assert env.completion_reward == COMPLETION_REWARD == 10.0
    assert env.misallocation_penalty == MISALLOCATION_PENALTY == -5.0


def _total_reward_of_a_fixed_plan(**kwargs):
    # One CPU, GPU-heavy-or-not jobs: always assign job 0 to machine 0 when free.
    env = ClusterEnv(n_cpus=1, n_gpus=0, **kwargs)
    env.reset(seed=0, options={"n_jobs": 3})
    total, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        _, reward, terminated, truncated, _ = env.step(0 if env.action_masks()[0] else env.wait_action)
        total += reward
    return total, env


def test_reward_weights_scale_the_matching_reward_terms():
    base, env = _total_reward_of_a_fixed_plan()
    records = env.job_records()
    total_wait = sum(r["start_time"] - r["arrival_time"] for r in records)
    n_mis = sum(r["job_type"] == JOB_TYPE_GPU_HEAVY for r in records)  # only CPU here
    assert base == -1.0 * total_wait + 10.0 * 3 - 5.0 * n_mis

    shaped, _ = _total_reward_of_a_fixed_plan(
        wait_penalty=-2.0, completion_reward=1.0, misallocation_penalty=-7.0
    )
    assert shaped == -2.0 * total_wait + 1.0 * 3 - 7.0 * n_mis


def test_reward_weight_signs_are_validated():
    import pytest

    with pytest.raises(ValueError):
        ClusterEnv(wait_penalty=1.0)
    with pytest.raises(ValueError):
        ClusterEnv(misallocation_penalty=3.0)
    ClusterEnv(completion_reward=0.0)  # zero or negative completion reward is allowed


# ----- Invalid-action penalty --------------------------------------------------


def test_default_invalid_action_penalty_is_the_module_constant():
    from sim_env.cluster_env import INVALID_ACTION_PENALTY

    assert ClusterEnv().invalid_action_penalty == INVALID_ACTION_PENALTY == -2.0


def test_invalid_action_is_penalized_but_wait_is_not():
    # One CPU and one job with runtime 5: put the job on the CPU first, so the
    # queue is empty (no wait penalty) and nothing finishes in the next step.
    env = ClusterEnv(n_cpus=1, n_gpus=0, min_job_time=5, max_job_time=5)
    env.reset(seed=0, options={"n_jobs": 1})
    env.step(0)
    _, reward, _, _, info = env.step(0)  # job 0 no longer exists -> invalid
    assert info["invalid_action"] and reward == -2.0
    _, reward, _, _, info = env.step(env.wait_action)  # WAIT is a valid choice
    assert not info["invalid_action"] and reward == 0.0


def test_invalid_action_penalty_is_configurable_and_validated():
    import pytest

    env = ClusterEnv(n_cpus=1, n_gpus=0, min_job_time=5, max_job_time=5, invalid_action_penalty=0.0)
    env.reset(seed=0, options={"n_jobs": 1})
    env.step(0)
    _, reward, _, _, info = env.step(0)
    assert info["invalid_action"] and reward == 0.0  # 0.0 turns the penalty off
    with pytest.raises(ValueError):
        ClusterEnv(invalid_action_penalty=1.0)


# ----- total_arrived_jobs ------------------------------------------------------


def test_total_arrived_jobs_counts_initial_jobs_at_reset():
    env = ClusterEnv()
    _, info = env.reset(seed=0, options={"n_jobs": 7})
    assert info["total_arrived_jobs"] == env.total_arrived_jobs == 7


def test_total_arrived_jobs_includes_jobs_that_arrive_later():
    env = ClusterEnv(n_initial_jobs=3, arrival_rate=1.0, max_arrivals=12)
    env.reset(seed=1)
    env.action_space.seed(1)  # reproducible random actions
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        # Every job that entered is waiting, running or finished.
        running = int(env._machine_busy.sum())
        assert info["total_arrived_jobs"] == info["queue_length"] + running + info["jobs_completed"]
    assert info["total_arrived_jobs"] == 3 + 12 == len(env.job_records())
