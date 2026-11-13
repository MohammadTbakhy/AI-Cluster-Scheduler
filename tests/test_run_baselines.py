"""Tests for the command-line runner's environment construction."""

import sys

import run_baselines
from agents import SmartGreedyPolicy
from sim_env.cluster_env import JOB_TYPE_GPU_HEAVY, MACHINE_CPU


def build(*argv):
    old = sys.argv
    sys.argv = ["run_baselines.py", *argv]
    try:
        return run_baselines.build_env(run_baselines.parse_args())
    finally:
        sys.argv = old


def test_no_flags_builds_the_original_environment():
    env = build()
    assert (env.n_cpus, env.n_gpus, env.n_initial_jobs) == (4, 2, 10)
    assert set(env.runtime_factors.values()) == {1.0}


def test_scenario_is_applied_and_flags_override_it():
    env = build("--scenario", "online")
    assert env.n_initial_jobs == 5
    env = build("--scenario", "online", "--n-jobs", "8", "--n-gpus", "3")
    assert env.n_initial_jobs == 8 and env.n_gpus == 3


def test_runtime_factor_flag_adds_to_the_scenario_factors():
    env = build("--scenario", "default", "--gpu-heavy-on-cpu-factor", "2")
    assert env.runtime_factors[(JOB_TYPE_GPU_HEAVY, MACHINE_CPU)] == 2.0
    env = build("--scenario", "slow_misallocation", "--gpu-heavy-on-cpu-factor", "5")
    assert env.runtime_factors[(JOB_TYPE_GPU_HEAVY, MACHINE_CPU)] == 5.0


def test_smart_greedy_is_benchmarked():
    assert SmartGreedyPolicy in run_baselines.POLICIES
