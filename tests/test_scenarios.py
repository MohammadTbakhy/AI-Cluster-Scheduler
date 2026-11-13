"""Tests for the scenario presets (sim_env/scenarios.py)."""

import pytest

from agents import FIFOPolicy, GreedyPolicy
from sim_env.scenarios import SCENARIOS, make_env, scenario_kwargs, split_seeds
from utils.evaluation import run_episode


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_builds_and_runs_to_the_end(name):
    env = make_env(name)
    result = run_episode(env, GreedyPolicy(env), seed=0)
    assert result["terminated"]
    assert result["jobs_total"] == result["jobs_completed"] >= 5


def test_default_scenario_equals_a_plain_env():
    from sim_env.cluster_env import ClusterEnv

    a = run_episode(make_env("default"), FIFOPolicy(ClusterEnv()), seed=3)
    plain = ClusterEnv()
    b = run_episode(plain, FIFOPolicy(plain), seed=3)
    assert a == b


def test_overrides_win_over_the_preset():
    env = make_env("online", n_gpus=5, max_arrivals=3)
    assert env.n_gpus == 5
    result = run_episode(env, FIFOPolicy(env), seed=0)
    assert result["jobs_total"] == 5 + 3  # 5 initial jobs + the overridden cap


def test_scenario_features_are_really_active():
    assert make_env("high_load").n_initial_jobs == 30
    online = run_episode(make_env("online"), FIFOPolicy(make_env("online")), seed=0)
    assert online["jobs_total"] == 35
    slow = make_env("slow_misallocation")
    assert max(slow.runtime_factors.values()) == 3.0
    assert make_env("gpu_bottleneck").job_source.gpu_heavy_prob == 0.8
    assert make_env("realistic").job_source.runtime_distribution == "lognormal"


def test_unknown_scenario_is_rejected_with_the_valid_names():
    with pytest.raises(ValueError, match="default"):
        make_env("nope")


def test_scenario_kwargs_returns_a_copy():
    kwargs = scenario_kwargs("slow_misallocation")
    kwargs["runtime_factors"][(2, 0)] = 99.0
    assert max(make_env("slow_misallocation").runtime_factors.values()) == 3.0


def test_scenario_is_reproducible():
    def run():
        env = make_env("realistic")
        return run_episode(env, GreedyPolicy(env), seed=4)

    assert run() == run()


def test_split_seeds_are_disjoint_and_sized():
    train, test = split_seeds(n_train=100, n_test=20)
    assert len(train) == 100 and len(test) == 20
    assert not set(train) & set(test)
    with pytest.raises(ValueError):
        split_seeds(10, 5, test_offset=5)
