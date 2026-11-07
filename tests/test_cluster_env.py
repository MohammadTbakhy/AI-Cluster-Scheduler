"""Tests for the simulator itself (sim_env/cluster_env.py)."""

import numpy as np

from sim_env.cluster_env import ClusterEnv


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
