"""Shared interface for every scheduling policy (baselines now, RL agent later).

A policy is built once from the environment and then, at every time step,
maps an observation to one integer action using the env's encoding:

    action = job_index * n_machines + machine_index,   WAIT = env.wait_action

Rule: a policy reads only *static* cluster configuration from the env
(number of machines, machine types, WAIT index). Every decision is made from
the observation alone, never from the env's internal queue, so baselines see
exactly what the RL agent sees.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY,
    JOB_TYPE_EMPTY,
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
)

JOB_TYPE_NAMES = {JOB_TYPE_CPU_HEAVY: "CPU-heavy", JOB_TYPE_GPU_HEAVY: "GPU-heavy"}


class BasePolicy(ABC):
    """Base class: subclasses implement ``select_action(obs) -> int``."""

    name = "Base"

    def __init__(self, env, verbose: bool = False) -> None:
        # Static hardware description; it never changes during an episode.
        self.n_machines = int(env.n_machines)
        self.machine_types = np.array(env.machine_types, copy=True)
        self.wait_action = int(env.wait_action)
        self.verbose = verbose
        # Local decision counter, used only to label the trace output.
        self.decision_step = 0

    def reset(self) -> None:
        """Call at the start of every episode (resets the trace counter)."""
        self.decision_step = 0

    def select_action(self, obs: dict) -> int:
        """Return one valid action for this observation."""
        action = self._choose(obs)
        self.decision_step += 1
        return int(action)

    @abstractmethod
    def _choose(self, obs: dict) -> int:
        """Policy-specific decision rule."""

    # ----- Shared helpers -------------------------------------------------

    def _encode(self, job_index: int, machine_index: int) -> int:
        """Map (job, machine) to the env's discrete action index."""
        return job_index * self.n_machines + machine_index

    @staticmethod
    def _free_machines(obs: dict) -> list[int]:
        """Indices of idle machines, in ascending order."""
        return [int(m) for m in np.flatnonzero(obs["machine_busy"] == 0)]

    @staticmethod
    def _visible_jobs(obs: dict) -> list[int]:
        """Indices of non-empty queue slots, in queue order (oldest first)."""
        return [int(j) for j in np.flatnonzero(obs["job_type"] != JOB_TYPE_EMPTY)]

    def _machine_name(self, machine_index: int) -> str:
        kind = "CPU" if self.machine_types[machine_index] == MACHINE_CPU else "GPU"
        return f"machine {machine_index} ({kind})"

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[{self.name}] step={self.decision_step} {msg}")

    def _assign(self, obs: dict, job_index: int, machine_index: int) -> int:
        """Log an assignment decision and return its encoded action."""
        job_type = JOB_TYPE_NAMES[int(obs["job_type"][job_index])]
        exec_time = float(obs["job_exec_time"][job_index])
        self._log(
            f"-> job {job_index} ({job_type}, exec={exec_time:g}) "
            f"on {self._machine_name(machine_index)}"
        )
        return self._encode(job_index, machine_index)

    def _wait(self, reason: str) -> int:
        self._log(f"-> WAIT ({reason})")
        return self.wait_action
