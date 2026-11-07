"""Gymnasium wrappers for ClusterEnv."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_env.cluster_env import N_JOB_TYPES


class NormalizeObs(gym.ObservationWrapper):
    """Scale every observation entry to [0, 1] (useful as neural-network input).

    - machine_busy: 0/1 as float
    - machine_time_to_completion, job_exec_time: divided by env.max_exec_time
    - job_wait_time: divided by env.max_wait_time
    - queue_length: divided by env.max_queue_length
    - job_type: divided by (N_JOB_TYPES - 1), so 0 / 0.5 / 1.0

    The env itself is not changed, so the baselines keep using the raw
    observations. Static config (n_machines, wait_action, ...) is available
    through ``wrapper.unwrapped``.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        base = env.unwrapped
        self._scale = {
            "machine_time_to_completion": base.max_exec_time,
            "job_exec_time": base.max_exec_time,
            "job_wait_time": base.max_wait_time,
            "queue_length": base.max_queue_length,
            "job_type": float(N_JOB_TYPES - 1),
            "machine_busy": 1.0,
        }
        self.observation_space = spaces.Dict(
            {
                key: spaces.Box(
                    low=0.0, high=1.0, shape=space.shape, dtype=np.float32
                )
                for key, space in env.observation_space.spaces.items()
            }
        )

    def observation(self, observation: dict) -> dict:
        return {
            key: np.clip(
                np.asarray(value, dtype=np.float32) / np.float32(self._scale[key]),
                0.0,
                1.0,
            )
            for key, value in observation.items()
        }
