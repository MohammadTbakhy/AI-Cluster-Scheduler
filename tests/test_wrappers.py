"""Tests for utils/wrappers.py."""

import numpy as np

from sim_env.cluster_env import ClusterEnv
from utils.wrappers import NormalizeObs


def test_normalized_observation_is_inside_unit_range_all_episode():
    env = NormalizeObs(ClusterEnv(n_initial_jobs=15))
    obs, _ = env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        for value in obs.values():
            assert value.dtype == np.float32
            assert value.min() >= 0.0 and value.max() <= 1.0
        assert env.observation_space.contains(obs)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())


def test_normalization_values_are_correct():
    base = ClusterEnv(n_cpus=1, n_gpus=0)
    env = NormalizeObs(base)
    raw, _ = base.reset(seed=0, options={"n_jobs": 3})
    norm = env.observation(raw)
    assert np.allclose(norm["job_exec_time"], raw["job_exec_time"] / base.max_exec_time)
    assert np.allclose(norm["queue_length"], 3 / base.max_queue_length)
    assert np.allclose(norm["job_type"], raw["job_type"] / 2)


def test_wrapper_does_not_change_actions_or_rewards():
    plain = ClusterEnv()
    wrapped = NormalizeObs(ClusterEnv())
    plain.reset(seed=4)
    wrapped.reset(seed=4)
    for action in (0, 7, plain.wait_action, 13):
        _, r1, t1, tr1, _ = plain.step(action)
        _, r2, t2, tr2, _ = wrapped.step(action)
        assert (r1, t1, tr1) == (r2, t2, tr2)
