"""Where the jobs of an episode come from.

``ClusterEnv`` does not create jobs itself; it asks a ``JobSource``. This lets us
switch from random synthetic jobs to jobs read from real cluster logs without
changing the environment.

A job is described by a small dict (a "job spec"):
``{"exec_time": float, "job_type": int}``. The env stamps it with an id and its
arrival time when it joins the queue.

Protocol used by the env, in this order:
1. ``reset()`` at the start of every episode.
2. ``initial_jobs(rng, n_jobs)`` once, to fill the queue at time 0.
3. ``arrivals(rng, sim_time)`` once at the end of every step.
4. ``has_pending_arrivals()`` to know whether the episode may still receive jobs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import math

import numpy as np

from sim_env.constants import JOB_TYPE_CPU_HEAVY, JOB_TYPE_GPU_HEAVY


class JobSource(ABC):
    """Interface for every job source."""

    # Largest nominal runtime this source can produce (used by the env to
    # validate runtime factors against ``max_exec_time``).
    max_runtime: float
    # Number of jobs at reset when the caller does not choose one.
    default_n_jobs: int

    @abstractmethod
    def reset(self) -> None:
        """Forget per-episode state (called at every ``env.reset``)."""

    @abstractmethod
    def initial_jobs(self, rng: np.random.Generator, n_jobs: int | None) -> list[dict]:
        """Jobs waiting in the queue at time 0. ``n_jobs=None`` = the default."""

    @abstractmethod
    def arrivals(self, rng: np.random.Generator, sim_time: int) -> list[dict]:
        """Jobs that arrive at time ``sim_time`` (called once per step)."""

    @abstractmethod
    def has_pending_arrivals(self) -> bool:
        """True while more jobs will still arrive later in this episode."""


class SyntheticJobSource(JobSource):
    """Random jobs: uniform job type and uniform integer runtime.

    With ``arrival_rate > 0`` each step also brings ``Poisson(arrival_rate)`` new
    jobs, up to ``max_arrivals`` new jobs per episode. The random draws happen in
    exactly the order the env used before job sources existed, so a given seed
    produces the same jobs as before.

    Workload shape (defaults reproduce the original behavior):
    - ``gpu_heavy_prob``: probability that a job is GPU-heavy (default 0.5).
    - ``runtime_distribution``: ``"uniform"`` (every integer in
      [min_job_time, max_job_time] equally likely) or ``"lognormal"``: many
      short jobs and a few long ones, like real clusters. The lognormal median is
      the geometric middle sqrt(min * max), ``runtime_sigma`` controls the spread,
      and values are rounded and clipped to [min_job_time, max_job_time].
    """

    RUNTIME_DISTRIBUTIONS = ("uniform", "lognormal")

    def __init__(
        self,
        n_initial_jobs: int = 10,
        min_job_time: int = 1,
        max_job_time: int = 10,
        arrival_rate: float = 0.0,
        max_arrivals: int | None = None,
        gpu_heavy_prob: float = 0.5,
        runtime_distribution: str = "uniform",
        runtime_sigma: float = 0.8,
    ) -> None:
        if n_initial_jobs < 1:
            raise ValueError("n_initial_jobs must be at least 1.")
        if min_job_time < 1 or max_job_time < min_job_time:
            raise ValueError("Job times must satisfy 1 <= min_job_time <= max_job_time.")
        if arrival_rate < 0:
            raise ValueError("arrival_rate must be >= 0.")
        if arrival_rate > 0 and (max_arrivals is None or max_arrivals < 1):
            raise ValueError(
                "max_arrivals (>= 1) is required when arrival_rate > 0, "
                "otherwise the episode could never terminate."
            )
        if not 0.0 <= gpu_heavy_prob <= 1.0:
            raise ValueError("gpu_heavy_prob must be between 0 and 1.")
        if runtime_distribution not in self.RUNTIME_DISTRIBUTIONS:
            raise ValueError(f"runtime_distribution must be one of {self.RUNTIME_DISTRIBUTIONS}.")
        if runtime_sigma <= 0:
            raise ValueError("runtime_sigma must be > 0.")
        self.gpu_heavy_prob = float(gpu_heavy_prob)
        self.runtime_distribution = runtime_distribution
        self.runtime_sigma = float(runtime_sigma)
        self.default_n_jobs = int(n_initial_jobs)
        self.min_job_time = int(min_job_time)
        self.max_job_time = int(max_job_time)
        self.max_runtime = float(max_job_time)
        self.arrival_rate = float(arrival_rate)
        self.max_arrivals = int(max_arrivals) if max_arrivals is not None else 0
        self._arrivals_left = 0
        self.reset()

    def reset(self) -> None:
        self._arrivals_left = self.max_arrivals if self.arrival_rate > 0 else 0

    def _sample_job_type(self, rng: np.random.Generator) -> int:
        if self.gpu_heavy_prob == 0.5:
            # A fair coin: keep the original draw so old seeds give the same jobs.
            return int(rng.integers(JOB_TYPE_CPU_HEAVY, JOB_TYPE_GPU_HEAVY + 1))
        is_gpu_heavy = rng.random() < self.gpu_heavy_prob
        return JOB_TYPE_GPU_HEAVY if is_gpu_heavy else JOB_TYPE_CPU_HEAVY

    def _sample_exec_time(self, rng: np.random.Generator) -> float:
        if self.runtime_distribution == "uniform":
            return float(rng.integers(self.min_job_time, self.max_job_time + 1))
        median = math.sqrt(self.min_job_time * self.max_job_time)
        raw = rng.lognormal(mean=math.log(median), sigma=self.runtime_sigma)
        return float(min(max(round(raw), self.min_job_time), self.max_job_time))

    def _sample_job(self, rng: np.random.Generator) -> dict:
        # Type first, then runtime: this order is part of the reproducibility contract.
        job_type = self._sample_job_type(rng)
        exec_time = self._sample_exec_time(rng)
        return {"exec_time": exec_time, "job_type": job_type}

    def initial_jobs(self, rng: np.random.Generator, n_jobs: int | None) -> list[dict]:
        n = self.default_n_jobs if n_jobs is None else n_jobs
        return [self._sample_job(rng) for _ in range(n)]

    def arrivals(self, rng: np.random.Generator, sim_time: int) -> list[dict]:
        if self._arrivals_left <= 0:
            return []
        n_new = min(int(rng.poisson(self.arrival_rate)), self._arrivals_left)
        self._arrivals_left -= n_new
        return [self._sample_job(rng) for _ in range(n_new)]

    def has_pending_arrivals(self) -> bool:
        return self._arrivals_left > 0


class TraceJobSource(JobSource):
    """Replay a fixed list of jobs, each with its own arrival time.

    ``trace`` is a list of dicts with keys ``arrival_time`` (int, simulation time
    units), ``exec_time`` (>= 1) and ``job_type`` (1 or 2). Jobs with
    ``arrival_time <= 0`` form the initial queue; every later job joins the queue
    at the end of the step that reaches its arrival time. Replaying is
    deterministic: the random generator is never used.

    ``n_jobs`` (from ``env.reset(options={"n_jobs": n})``) caps how many jobs of
    the trace are used, taken in order of arrival.
    """

    def __init__(self, trace: list[dict]) -> None:
        if not trace:
            raise ValueError("A trace needs at least one job.")
        for job in trace:
            if job["exec_time"] < 1:
                raise ValueError("Every trace job needs exec_time >= 1.")
            if job["job_type"] not in (JOB_TYPE_CPU_HEAVY, JOB_TYPE_GPU_HEAVY):
                raise ValueError("job_type must be 1 (CPU-heavy) or 2 (GPU-heavy).")
        # Stable sort keeps the original file order for jobs with equal arrival time.
        self._trace = sorted(
            (
                {
                    "arrival_time": int(job["arrival_time"]),
                    "exec_time": float(job["exec_time"]),
                    "job_type": int(job["job_type"]),
                }
                for job in trace
            ),
            key=lambda job: job["arrival_time"],
        )
        self.default_n_jobs = len(self._trace)
        self.max_runtime = max(job["exec_time"] for job in self._trace)
        self._used: list[dict] = []
        self._next = 0
        self.reset()

    def reset(self) -> None:
        self._used = self._trace
        self._next = 0

    @staticmethod
    def _spec(job: dict) -> dict:
        return {"exec_time": job["exec_time"], "job_type": job["job_type"]}

    def initial_jobs(self, rng: np.random.Generator, n_jobs: int | None) -> list[dict]:
        self._used = self._trace if n_jobs is None else self._trace[:n_jobs]
        initial = []
        while self._next < len(self._used) and self._used[self._next]["arrival_time"] <= 0:
            initial.append(self._spec(self._used[self._next]))
            self._next += 1
        return initial

    def arrivals(self, rng: np.random.Generator, sim_time: int) -> list[dict]:
        new = []
        while self._next < len(self._used) and self._used[self._next]["arrival_time"] <= sim_time:
            new.append(self._spec(self._used[self._next]))
            self._next += 1
        return new

    def has_pending_arrivals(self) -> bool:
        return self._next < len(self._used)
