"""Gymnasium environment for heterogeneous cluster job scheduling.

This module is the discrete-time cluster simulator. All identifiers, comments,
and documentation in this file are in English.

Markov Decision Process (see also ``mdp_design.md`` and ``README.md``):
- State: machine busy flags, remaining runtimes, and the first 10 queued jobs
  (estimated runtime, CPU-heavy vs GPU-heavy type, waiting time).
- Action: assign one visible job to one machine, or WAIT.
- Reward: -1 per waiting job, +10 per job that finishes this step, -5 if a
  GPU-heavy job is assigned to a CPU, -2 if the action was invalid.

``reset`` samples an initial job queue. ``step`` applies the action, advances
time by one unit, updates machines and the queue, then returns the Gymnasium
tuple (observation, reward, terminated, truncated, info).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

if __package__ in (None, ""):
    # Started as a script (``python sim_env/cluster_env.py``): put the repository
    # root on the path so the ``sim_env.*`` imports below work.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_env.constants import (  # noqa: E402  (re-exported: other modules import them from here)
    JOB_TYPE_CPU_HEAVY,
    JOB_TYPE_EMPTY,
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
    MACHINE_GPU,
    N_JOB_TYPES,
)
from sim_env.job_sources import JobSource, SyntheticJobSource  # noqa: E402

# Observed prefix of the waiting queue (MDP: first 10 jobs).
MAX_QUEUE_OBSERVE = 10

# job_type encoding (see sim_env/constants.py):
# 0 = empty slot, 1 = CPU-heavy, 2 = GPU-heavy; machines: 0 = CPU, 1 = GPU.

WAIT_PENALTY = -1.0
COMPLETION_REWARD = 10.0
MISALLOCATION_PENALTY = -5.0
# Choosing a missing job or a busy machine wastes the step; this small penalty
# stops a learning agent from repeating such actions (use action_masks() to
# avoid them completely).
INVALID_ACTION_PENALTY = -2.0


class ClusterEnv(gym.Env):
    """RL environment: assign queued jobs to heterogeneous processors, or wait."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_cpus: int = 4,
        n_gpus: int = 2,
        n_initial_jobs: int = 10,
        min_job_time: int = 1,
        max_job_time: int = 10,
        max_exec_time: float = 100.0,
        max_wait_time: float = 1000.0,
        max_queue_length: float = 1000.0,
        max_episode_steps: int = 1000,
        arrival_rate: float = 0.0,
        max_arrivals: int | None = None,
        runtime_factors: dict[tuple[int, int], float] | None = None,
        wasted_gpu_penalty: float = 0.0,
        wait_penalty: float = WAIT_PENALTY,
        completion_reward: float = COMPLETION_REWARD,
        misallocation_penalty: float = MISALLOCATION_PENALTY,
        invalid_action_penalty: float = INVALID_ACTION_PENALTY,
        job_source: JobSource | None = None,
        gpu_heavy_prob: float = 0.5,
        runtime_distribution: str = "uniform",
        runtime_sigma: float = 0.8,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if n_cpus < 0 or n_gpus < 0 or (n_cpus + n_gpus) < 1:
            raise ValueError("Need at least one processor (CPU and/or GPU).")
        self.n_cpus = n_cpus
        self.n_gpus = n_gpus
        self.n_machines = n_cpus + n_gpus
        # Where jobs come from. By default: random jobs built from the
        # n_initial_jobs / min_job_time / max_job_time / arrival_rate /
        # max_arrivals / gpu_heavy_prob / runtime_distribution / runtime_sigma
        # arguments; pass ``job_source`` (e.g. a TraceJobSource) to replay other
        # jobs, in which case those arguments are ignored.
        self.job_source = job_source or SyntheticJobSource(
            n_initial_jobs=n_initial_jobs,
            min_job_time=min_job_time,
            max_job_time=max_job_time,
            arrival_rate=arrival_rate,
            max_arrivals=max_arrivals,
            gpu_heavy_prob=gpu_heavy_prob,
            runtime_distribution=runtime_distribution,
            runtime_sigma=runtime_sigma,
        )
        self.n_initial_jobs = self.job_source.default_n_jobs
        self.max_exec_time = float(max_exec_time)
        self.max_wait_time = float(max_wait_time)
        self.max_queue_length = float(max_queue_length)
        self.max_episode_steps = int(max_episode_steps)
        self.render_mode = render_mode

        # Reward weights. The defaults are the module constants (the project's MDP
        # design); other values are only for reward-shaping experiments.
        if wait_penalty > 0 or misallocation_penalty > 0 or invalid_action_penalty > 0:
            raise ValueError(
                "wait_penalty, misallocation_penalty and invalid_action_penalty must be <= 0."
            )
        self.wait_penalty = float(wait_penalty)
        self.completion_reward = float(completion_reward)
        self.misallocation_penalty = float(misallocation_penalty)
        self.invalid_action_penalty = float(invalid_action_penalty)
        # Extra reward (<= 0) when a CPU-heavy job occupies a GPU, i.e. the
        # opposite direction of MISALLOCATION_PENALTY. 0.0 = not penalized.
        if wasted_gpu_penalty > 0:
            raise ValueError("wasted_gpu_penalty must be <= 0 (it is a penalty).")
        self.wasted_gpu_penalty = float(wasted_gpu_penalty)
        # Runtime multiplier per (job_type, machine_type); 1.0 = the job's
        # nominal exec_time. E.g. {(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): 3.0} makes a
        # GPU-heavy job take 3x longer on a CPU. Actual runtime is rounded up to a
        # whole number of time steps (at least 1).
        self.runtime_factors = {
            (job_type, machine_type): 1.0
            for job_type in (JOB_TYPE_CPU_HEAVY, JOB_TYPE_GPU_HEAVY)
            for machine_type in (MACHINE_CPU, MACHINE_GPU)
        }
        for key, factor in (runtime_factors or {}).items():
            if key not in self.runtime_factors:
                raise ValueError(f"Unknown runtime_factors key {key}.")
            if factor <= 0:
                raise ValueError("runtime_factors values must be > 0.")
            self.runtime_factors[key] = float(factor)
        if self._runtime(self.job_source.max_runtime, max(self.runtime_factors.values())) > self.max_exec_time:
            raise ValueError(
                "The slowest possible runtime exceeds max_exec_time; "
                "increase max_exec_time or lower the factors."
            )

        # First n_cpus machines are CPUs; remaining machines are GPUs.
        self.machine_types = np.array(
            [MACHINE_CPU] * n_cpus + [MACHINE_GPU] * n_gpus,
            dtype=np.int64,
        )

        # --- Observation space (S_t) ---
        self.observation_space = spaces.Dict(
            {
                "machine_busy": spaces.MultiBinary(self.n_machines),
                "machine_time_to_completion": spaces.Box(
                    low=0.0,
                    high=self.max_exec_time,
                    shape=(self.n_machines,),
                    dtype=np.float32,
                ),
                "job_exec_time": spaces.Box(
                    low=0.0,
                    high=self.max_exec_time,
                    shape=(MAX_QUEUE_OBSERVE,),
                    dtype=np.float32,
                ),
                "job_type": spaces.MultiDiscrete([N_JOB_TYPES] * MAX_QUEUE_OBSERVE),
                "job_wait_time": spaces.Box(
                    low=0.0,
                    high=self.max_wait_time,
                    shape=(MAX_QUEUE_OBSERVE,),
                    dtype=np.float32,
                ),
                # True queue size, including the jobs beyond the 10 visible slots.
                "queue_length": spaces.Box(
                    low=0.0,
                    high=self.max_queue_length,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )

        # --- Action space (A_t) ---
        # Discrete 0 .. N*M-1 -> (job_index, machine_index); last index is WAIT.
        self.n_assign_actions = MAX_QUEUE_OBSERVE * self.n_machines
        self.wait_action = self.n_assign_actions
        self.action_space = spaces.Discrete(self.n_assign_actions + 1)

        self._reset_internal_state()

    def decode_action(self, action: int) -> tuple[int | None, int | None]:
        """Map a Discrete action to (job_index, machine_index), or (None, None) for WAIT."""
        action = int(action)
        if action == self.wait_action:
            return None, None
        if action < 0 or action >= self.n_assign_actions:
            return None, None
        job_index = action // self.n_machines
        machine_index = action % self.n_machines
        return job_index, machine_index

    def action_masks(self) -> np.ndarray:
        """Boolean mask over all actions: True where the action is valid now.

        An assignment (job, machine) is valid when the job exists in the queue
        and the machine is idle. WAIT is always valid. Agents can use this mask
        to avoid wasting a time step on an invalid action.
        """
        mask = np.zeros(self.n_assign_actions + 1, dtype=bool)
        free = self._machine_busy == 0
        n_visible = min(len(self.job_queue), MAX_QUEUE_OBSERVE)
        for job_index in range(n_visible):
            start = job_index * self.n_machines
            mask[start : start + self.n_machines] = free
        mask[self.wait_action] = True
        return mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self._reset_internal_state()

        n_jobs = None  # None = the job source's default
        if options and "n_jobs" in options:
            n_jobs = int(options["n_jobs"])
            if n_jobs < 1:
                raise ValueError("n_jobs in options must be at least 1.")

        self.job_source.reset()
        for spec in self.job_source.initial_jobs(self.np_random, n_jobs):
            self.job_queue.append(self._new_job(spec))
        self._sync_obs_from_state()
        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        action_int = int(action)
        job_index, machine_index = self.decode_action(action_int)

        assigned = False
        invalid_action = False
        misallocated = False
        wasted_gpu = False
        allocated_job_type: int | None = None

        if action_int == self.wait_action:
            pass  # Explicit valid WAIT
        elif (
            job_index is None
            or machine_index is None
            or job_index >= len(self.job_queue)
            or machine_index < 0
            or machine_index >= self.n_machines
            or bool(self._machine_busy[machine_index])
        ):
            invalid_action = True
        else:
            job = self.job_queue.pop(job_index)
            allocated_job_type = int(job["job_type"])
            self._machine_busy[machine_index] = 1
            run_time = self._runtime(
                job["exec_time"],
                self.runtime_factors[(allocated_job_type, int(self.machine_types[machine_index]))],
            )
            self._machine_ttc[machine_index] = run_time
            job["start_time"] = self.sim_time
            job["run_time"] = run_time
            job["machine"] = machine_index
            self._running_jobs[machine_index] = job
            assigned = True
            if (
                allocated_job_type == JOB_TYPE_GPU_HEAVY
                and self.machine_types[machine_index] == MACHINE_CPU
            ):
                misallocated = True
            if (
                allocated_job_type == JOB_TYPE_CPU_HEAVY
                and self.machine_types[machine_index] == MACHINE_GPU
            ):
                wasted_gpu = True

        # Advance simulated time by one step and update machine / queue state.
        self.sim_time += 1
        self.episode_steps += 1

        busy = self._machine_busy.astype(bool)
        self._machine_ttc[busy] -= 1.0
        completed_mask = busy & (self._machine_ttc <= 0.0)
        finished = int(np.count_nonzero(completed_mask))
        self._machine_ttc[completed_mask] = 0.0
        self._machine_busy[completed_mask] = 0
        self.jobs_completed += finished
        for machine_index in np.flatnonzero(completed_mask):
            done = self._running_jobs.pop(int(machine_index))
            done["finish_time"] = self.sim_time
            self.completed_jobs.append(done)

        for job in self.job_queue:
            job["wait_time"] = min(job["wait_time"] + 1.0, self.max_wait_time)

        reward = self.wait_penalty * len(self.job_queue)
        reward += self.completion_reward * finished
        if misallocated:
            reward += self.misallocation_penalty
        if wasted_gpu:
            reward += self.wasted_gpu_penalty
        if invalid_action:
            reward += self.invalid_action_penalty

        # New jobs join at the end of the step: they were not waiting during it
        # (no penalty yet) and become visible in the next observation.
        self._add_arrivals()

        terminated = (
            len(self.job_queue) == 0
            and not self.job_source.has_pending_arrivals()
            and not bool(np.any(self._machine_busy))
        )
        truncated = self.episode_steps >= self.max_episode_steps and not terminated

        self._sync_obs_from_state()
        info = self._get_info()
        info.update(
            {
                "assigned": assigned,
                "invalid_action": invalid_action,
                "misallocated": misallocated,
                "wasted_gpu": wasted_gpu,
                "jobs_finished_this_step": finished,
                "allocated_job_type": allocated_job_type,
            }
        )
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> None:
        if self.render_mode != "human":
            return
        obs = self._get_obs()
        print(
            f"t={self.sim_time} queue={len(self.job_queue)} "
            f"completed={self.jobs_completed}"
        )
        print(f"  machine_busy: {obs['machine_busy']}")
        print(f"  ttc:          {obs['machine_time_to_completion']}")
        print(f"  job_type:     {obs['job_type']}")
        print(f"  job_exec:     {obs['job_exec_time']}")
        print(f"  job_wait:     {obs['job_wait_time']}")
        print(f"  queue_length: {obs['queue_length']}")

    def _reset_internal_state(self) -> None:
        self.sim_time = 0
        self.episode_steps = 0
        self.jobs_completed = 0
        self.job_queue: list[dict] = []
        # Per-job records: every job ever created, the finished ones, and the
        # jobs currently running (machine index -> job).
        self._all_jobs: list[dict] = []
        self.completed_jobs: list[dict] = []
        self._running_jobs: dict[int, dict] = {}
        self._machine_busy = np.zeros(self.n_machines, dtype=np.int8)
        self._machine_ttc = np.zeros(self.n_machines, dtype=np.float32)
        self._job_exec_time = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.float32)
        self._job_type = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.int64)
        self._job_wait_time = np.zeros(MAX_QUEUE_OBSERVE, dtype=np.float32)

    def _new_job(self, spec: dict) -> dict:
        """Create the record of a job that joins the queue right now."""
        exec_time = float(spec["exec_time"])
        job_type = int(spec["job_type"])
        job = {
            "id": len(self._all_jobs),
            "exec_time": exec_time,
            "job_type": job_type,
            "wait_time": 0.0,
            "arrival_time": self.sim_time,
            "start_time": None,
            "finish_time": None,
            "machine": None,
            "run_time": None,
        }
        self._all_jobs.append(job)
        return job

    @staticmethod
    def _runtime(exec_time: float, factor: float) -> float:
        """Actual runtime in whole time steps (rounded up, at least 1)."""
        return float(max(1, math.ceil(exec_time * factor - 1e-9)))

    def _add_arrivals(self) -> None:
        """Append the jobs the source says arrive at the current time."""
        for spec in self.job_source.arrivals(self.np_random, self.sim_time):
            self.job_queue.append(self._new_job(spec))

    @property
    def total_arrived_jobs(self) -> int:
        """Number of jobs that have entered the system so far this episode.

        Counts the initial queue plus every job that arrived later (waiting,
        running or finished). It is read from the per-job records, so it can
        never disagree with ``job_records()``.
        """
        return len(self._all_jobs)

    def job_records(self) -> list[dict]:
        """Copies of the records of every job created so far, ordered by job id.

        Each record has: id, exec_time, job_type, arrival_time, start_time,
        finish_time, machine, run_time (actual time on the machine). ``start_time`` / ``finish_time`` / ``machine`` are
        None until the job starts / finishes. Times are simulation time units.
        This is for evaluation only; policies must decide from ``obs``.
        """
        return [dict(job) for job in self._all_jobs]

    def _sync_obs_from_state(self) -> None:
        self._job_exec_time.fill(0.0)
        self._job_type.fill(JOB_TYPE_EMPTY)
        self._job_wait_time.fill(0.0)
        visible = self.job_queue[:MAX_QUEUE_OBSERVE]
        for i, job in enumerate(visible):
            self._job_exec_time[i] = min(float(job["exec_time"]), self.max_exec_time)
            self._job_type[i] = int(job["job_type"])
            self._job_wait_time[i] = min(float(job["wait_time"]), self.max_wait_time)

    def _get_obs(self) -> dict:
        return {
            "machine_busy": self._machine_busy.copy(),
            # Clip only the copy handed to the agent; the internal remaining
            # time must never be altered by the observation bounds.
            "machine_time_to_completion": np.clip(
                self._machine_ttc, 0.0, self.max_exec_time
            ),
            "job_exec_time": self._job_exec_time.copy(),
            "job_type": self._job_type.copy(),
            "job_wait_time": self._job_wait_time.copy(),
            "queue_length": np.array(
                [min(float(len(self.job_queue)), self.max_queue_length)],
                dtype=np.float32,
            ),
        }

    def _get_info(self) -> dict:
        return {
            "n_machines": self.n_machines,
            "wait_action": self.wait_action,
            "sim_time": self.sim_time,
            "queue_length": len(self.job_queue),
            "jobs_completed": self.jobs_completed,
            "total_arrived_jobs": self.total_arrived_jobs,
            "action_mask": self.action_masks(),
        }


# Make the env available as gym.make("ClusterScheduler-v0") once this module is imported.
ENV_ID = "ClusterScheduler-v0"
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="sim_env.cluster_env:ClusterEnv")


if __name__ == "__main__":
    env = ClusterEnv()
    obs, info = env.reset(seed=0)
    print("observation_space:", env.observation_space)
    print("action_space:", env.action_space)
    print("initial queue_length:", info["queue_length"])

    terminated = truncated = False
    total_reward = 0.0
    steps = 0
    while not (terminated or truncated):
        action = int(env.action_space.sample())
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

    print(
        f"random episode: steps={steps} reward={total_reward:.1f} "
        f"completed={info['jobs_completed']} terminated={terminated} truncated={truncated}"
    )
