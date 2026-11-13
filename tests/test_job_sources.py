"""Tests for job sources (sim_env/job_sources.py) and the CSV loader."""

from pathlib import Path

import pytest

from agents import FIFOPolicy, GreedyPolicy
from sim_env.cluster_env import JOB_TYPE_CPU_HEAVY, JOB_TYPE_GPU_HEAVY, ClusterEnv
from sim_env.job_sources import SyntheticJobSource, TraceJobSource
from utils.evaluation import run_episode
from utils.trace_loader import load_trace_csv

SAMPLE = Path(__file__).parent / "data" / "sample_trace.csv"


def trace_env():
    return ClusterEnv(n_cpus=2, n_gpus=1, job_source=TraceJobSource(load_trace_csv(SAMPLE)))


# ----- Synthetic source -------------------------------------------------------


def test_default_env_uses_a_synthetic_source():
    env = ClusterEnv(n_initial_jobs=7)
    assert isinstance(env.job_source, SyntheticJobSource)
    assert env.n_initial_jobs == 7


def test_explicit_synthetic_source_matches_the_env_arguments():
    # Same seed -> same jobs whether the source is built by the env or by hand.
    def jobs(env):
        env.reset(seed=11)
        for _ in range(10):
            env.step(env.wait_action)
        return [(r["arrival_time"], r["exec_time"], r["job_type"]) for r in env.job_records()]

    by_args = ClusterEnv(n_initial_jobs=6, arrival_rate=0.8, max_arrivals=9)
    by_source = ClusterEnv(
        job_source=SyntheticJobSource(n_initial_jobs=6, arrival_rate=0.8, max_arrivals=9)
    )
    assert jobs(by_args) == jobs(by_source)


def test_synthetic_source_validates_its_arguments():
    with pytest.raises(ValueError):
        SyntheticJobSource(n_initial_jobs=0)
    with pytest.raises(ValueError):
        SyntheticJobSource(min_job_time=5, max_job_time=2)
    with pytest.raises(ValueError):
        SyntheticJobSource(arrival_rate=1.0)  # needs max_arrivals


# ----- CSV loader -------------------------------------------------------------


def test_loader_reads_the_sample_trace():
    trace = load_trace_csv(SAMPLE)
    assert len(trace) == 5
    assert trace[0] == {"arrival_time": 0, "exec_time": 4.0, "job_type": JOB_TYPE_CPU_HEAVY}
    assert trace[1]["job_type"] == JOB_TYPE_GPU_HEAVY
    assert [j["arrival_time"] for j in trace] == [0, 0, 2, 2, 7]


def test_loader_converts_time_units_and_shifts_to_zero(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("arrival_time,runtime,job_type\n100,90,cpu\n160,10,2\n")
    trace = load_trace_csv(f, time_unit=60)  # seconds -> one-minute steps
    assert trace[0]["arrival_time"] == 0 and trace[0]["exec_time"] == 2.0  # ceil(1.5)
    assert trace[1]["arrival_time"] == 1  # ceil(160/60) = 3 minus ceil(100/60) = 2
    assert trace[1]["exec_time"] == 1.0  # never below 1 step


def test_loader_rejects_bad_files(tmp_path):
    bad_type = tmp_path / "a.csv"
    bad_type.write_text("arrival_time,runtime,job_type\n0,3,tpu\n")
    with pytest.raises(ValueError, match="unknown job_type"):
        load_trace_csv(bad_type)
    no_column = tmp_path / "b.csv"
    no_column.write_text("arrival_time,runtime\n0,3\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_trace_csv(no_column)
    with pytest.raises(ValueError):
        TraceJobSource([])


# ----- Trace source -----------------------------------------------------------


def test_trace_jobs_arrive_at_their_trace_times():
    env = trace_env()
    obs, info = env.reset(seed=0)
    assert info["queue_length"] == 2  # the two jobs with arrival_time 0
    assert obs["queue_length"][0] == 2
    for _ in range(8):
        env.step(env.wait_action)
    assert [r["arrival_time"] for r in env.job_records()] == [0, 0, 2, 2, 7]
    assert env.n_initial_jobs == 5


def test_trace_replay_is_deterministic_and_ignores_the_seed():
    def run(seed):
        env = trace_env()
        result = run_episode(env, GreedyPolicy(env), seed=seed)
        result.pop("seed")
        return result

    first, second = run(1), run(99)
    assert first == second
    assert first["jobs_total"] == first["jobs_completed"] == 5 and first["terminated"]


def test_episode_waits_for_a_late_trace_job():
    # The last job arrives at t=7 (runtime 6), long after the early ones are done.
    env = trace_env()
    result = run_episode(env, FIFOPolicy(env), seed=0)
    assert result["makespan"] >= 7 + 6
    assert env.job_records()[-1]["start_time"] >= 7


def test_trace_n_jobs_option_caps_the_trace():
    env = trace_env()
    result = run_episode(env, FIFOPolicy(env), seed=0, n_jobs=3)
    assert result["jobs_total"] == 3


def test_trace_with_long_jobs_requires_a_large_enough_max_exec_time():
    trace = [{"arrival_time": 0, "exec_time": 500, "job_type": 1}]
    with pytest.raises(ValueError):
        ClusterEnv(job_source=TraceJobSource(trace))  # default max_exec_time = 100
    env = ClusterEnv(job_source=TraceJobSource(trace), max_exec_time=500)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


# ----- Configurable workload --------------------------------------------------


def sample_jobs(n=2000, **kwargs):
    env = ClusterEnv(n_initial_jobs=n, max_exec_time=100, **kwargs)
    env.reset(seed=0)
    return env.job_records()


def test_gpu_heavy_prob_controls_the_job_mix():
    for prob in (0.0, 0.2, 0.9, 1.0):
        jobs = sample_jobs(gpu_heavy_prob=prob)
        share = sum(j["job_type"] == JOB_TYPE_GPU_HEAVY for j in jobs) / len(jobs)
        assert abs(share - prob) < 0.04


def test_default_job_mix_is_still_a_fair_coin():
    jobs = sample_jobs()
    share = sum(j["job_type"] == JOB_TYPE_GPU_HEAVY for j in jobs) / len(jobs)
    assert abs(share - 0.5) < 0.04


def test_lognormal_runtimes_stay_in_range_and_are_skewed_to_short_jobs():
    jobs = sample_jobs(min_job_time=1, max_job_time=50, runtime_distribution="lognormal")
    times = [j["exec_time"] for j in jobs]
    assert min(times) >= 1 and max(times) <= 50
    assert all(t == int(t) for t in times)
    median = sorted(times)[len(times) // 2]
    assert median < 10  # uniform on 1..50 would give about 25
    assert max(times) > 20  # but long jobs still exist (heavy tail)


def test_uniform_runtimes_cover_the_whole_range():
    times = {j["exec_time"] for j in sample_jobs(min_job_time=2, max_job_time=6)}
    assert times == {2.0, 3.0, 4.0, 5.0, 6.0}


def test_workload_parameters_are_validated():
    with pytest.raises(ValueError):
        ClusterEnv(gpu_heavy_prob=1.5)
    with pytest.raises(ValueError):
        ClusterEnv(runtime_distribution="pareto")
    with pytest.raises(ValueError):
        ClusterEnv(runtime_distribution="lognormal", runtime_sigma=0.0)


def test_workload_is_reproducible_with_the_same_seed():
    def jobs(seed):
        env = ClusterEnv(gpu_heavy_prob=0.3, runtime_distribution="lognormal", max_job_time=40)
        env.reset(seed=seed)
        return [(j["exec_time"], j["job_type"]) for j in env.job_records()]

    assert jobs(5) == jobs(5)
    assert jobs(5) != jobs(6)
