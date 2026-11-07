"""Tests for evaluate_policy / summarize / export_results and RandomValidPolicy."""

import csv
import json
import math

import pytest

from agents import FIFOPolicy, GreedyPolicy, RandomValidPolicy
from sim_env.cluster_env import ClusterEnv
from sim_env.scenarios import SCENARIOS, make_env
from utils.evaluation import METRIC_KEYS, evaluate_policy, export_results, run_episode, summarize


# ----- summarize --------------------------------------------------------------


def test_summarize_hand_computed_values():
    s = summarize([2.0, 4.0, 6.0, 8.0])
    assert s["mean"] == 5.0
    assert s["std"] == pytest.approx(math.sqrt(20 / 3))  # sample std (n - 1)
    assert s["ci95"] == pytest.approx(1.96 * s["std"] / 2)


def test_summarize_single_value_has_zero_spread():
    assert summarize([7.0]) == {"mean": 7.0, "std": 0.0, "ci95": 0.0}
    with pytest.raises(ValueError):
        summarize([])


# ----- evaluate_policy --------------------------------------------------------


def test_evaluate_policy_matches_individual_episodes():
    env = ClusterEnv()
    seeds = [0, 1, 2, 3]
    result = evaluate_policy(env, GreedyPolicy(env), seeds)
    expected = [run_episode(env, GreedyPolicy(env), seed) for seed in seeds]
    assert result["episodes"] == expected
    assert result["n_episodes"] == 4 and result["policy"] == "Greedy"
    assert result["all_terminated"]
    mean_reward = sum(e["total_reward"] for e in expected) / 4
    assert result["summary"]["total_reward"]["mean"] == pytest.approx(mean_reward)
    assert set(result["summary"]) == set(METRIC_KEYS)


def test_evaluate_policy_needs_seeds():
    env = ClusterEnv()
    with pytest.raises(ValueError):
        evaluate_policy(env, FIFOPolicy(env), [])


# ----- export -----------------------------------------------------------------


def test_export_csv_has_one_row_per_policy_and_episode(tmp_path):
    env = ClusterEnv()
    results = [evaluate_policy(env, cls(env), [0, 1, 2]) for cls in (FIFOPolicy, GreedyPolicy)]
    path = tmp_path / "out.csv"
    export_results(results, path)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert len(rows) == 6
    assert {r["policy"] for r in rows} == {"FIFO", "Greedy"}
    assert float(rows[0]["total_reward"]) == results[0]["episodes"][0]["total_reward"]


def test_export_json_contains_meta_and_summaries(tmp_path):
    env = ClusterEnv()
    result = evaluate_policy(env, FIFOPolicy(env), [0, 1])
    path = tmp_path / "out.json"
    export_results([result], path, meta={"scenario": "default"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["meta"] == {"scenario": "default"}
    assert data["policies"]["FIFO"]["summary"]["makespan"]["mean"] == (
        result["summary"]["makespan"]["mean"]
    )


def test_export_rejects_unknown_extension(tmp_path):
    with pytest.raises(ValueError):
        export_results([], tmp_path / "out.txt")


# ----- RandomValidPolicy ------------------------------------------------------


def test_random_valid_policy_never_chooses_an_invalid_action():
    for name in SCENARIOS:
        env = make_env(name)
        result = run_episode(env, RandomValidPolicy(env), seed=1)
        assert result["invalid_actions"] == 0
        assert result["terminated"]
        assert result["jobs_total"] == result["jobs_completed"]


def test_random_valid_policy_is_reproducible_and_independent_of_history():
    env = ClusterEnv()
    policy = RandomValidPolicy(env, seed=5)
    first = run_episode(env, policy, seed=2)
    run_episode(env, policy, seed=9)  # another episode in between
    again = run_episode(env, policy, seed=2)  # reset() restarts the random stream
    assert first == again
    other = run_episode(env, RandomValidPolicy(env, seed=6), seed=2)
    assert other != first


def test_random_valid_policy_waits_sometimes_and_assigns_sometimes():
    env = ClusterEnv()
    policy = RandomValidPolicy(env)
    obs, _ = env.reset(seed=0)
    actions = {policy.select_action(obs) for _ in range(200)}
    assert env.wait_action in actions
    assert len(actions) > 5


def test_random_valid_policy_traces_decisions_when_verbose(capsys):
    env = ClusterEnv()
    policy = RandomValidPolicy(env, verbose=True)
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        policy.select_action(obs)
    assert "[Random]" in capsys.readouterr().out
