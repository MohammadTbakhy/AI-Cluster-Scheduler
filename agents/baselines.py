"""Baseline scheduling policies: FIFO, SJF, Greedy, SmartGreedy, EASY Backfilling
and a random one.

All of them only choose among visible jobs and idle machines, so any
assignment they return is valid. FIFO and SJF are work-conserving: they
return WAIT only when no assignment is possible. ``RandomValidPolicy`` is the
lower bound a learned agent must clearly beat.
"""

from __future__ import annotations

import math

import numpy as np

from agents.base_policy import BasePolicy
from sim_env.constants import JOB_TYPE_GPU_HEAVY, MACHINE_CPU, MACHINE_GPU


class FIFOPolicy(BasePolicy):
    """First In, First Out: oldest job on the first idle machine (type-blind)."""

    name = "FIFO"

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs:
            return self._wait("queue is empty")
        if not machines:
            return self._wait("no idle machine")
        # Slot 0 is the oldest job; machines are scanned in index order.
        return self._assign(obs, jobs[0], machines[0])


class SJFPolicy(BasePolicy):
    """Shortest Job First: shortest visible job on the first idle machine (type-blind)."""

    name = "SJF"

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs:
            return self._wait("queue is empty")
        if not machines:
            return self._wait("no idle machine")
        # min() keeps the first minimum it sees, so ties go to the oldest job.
        shortest = min(jobs, key=lambda j: obs["job_exec_time"][j])
        return self._assign(obs, shortest, machines[0])


class GreedyPolicy(BasePolicy):
    """Type-aware Greedy: shortest job that can run on a matching idle machine.

    Rules, applied at every step:
    1. Candidate pairs are (visible job, idle machine) with matching types:
       GPU-heavy -> GPU, CPU-heavy -> CPU.
    2. Pick the candidate job with the smallest exec time; ties go to the
       oldest job (lowest queue index). Put it on the lowest-index idle
       machine of the matching type.
    3. If no matching pair exists, WAIT for a matching machine to free up
       instead of misallocating.
    Exception: if the cluster has no machine at all of a job's preferred
    type, that job may use any idle machine (otherwise it would wait forever).
    """

    name = "Greedy"

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs:
            return self._wait("queue is empty")
        if not machines:
            return self._wait("no idle machine")

        pair = self._shortest_matching_pair(obs, jobs, machines)
        if pair is not None:
            return self._assign(obs, *pair)
        return self._wait("no idle machine matches any visible job type")

    def _shortest_matching_pair(
        self, obs: dict, jobs: list[int], machines: list[int]
    ) -> tuple[int, int] | None:
        """Rules 1-2: (job, machine) of the shortest job with a matching idle machine."""
        # Scan jobs from shortest to longest; sorted() is stable, so equal
        # exec times keep queue order (oldest first).
        for job in sorted(jobs, key=lambda j: obs["job_exec_time"][j]):
            job_type = int(obs["job_type"][job])
            for machine in machines:
                if self._compatible(job_type, machine):
                    return job, machine
        return None


class SmartGreedyPolicy(GreedyPolicy):
    """Cost-aware Greedy: may run a GPU-heavy job on an idle CPU when that is faster.

    Rules, applied at every step:
    1. Exactly like ``GreedyPolicy``: if some visible job has an idle machine of
       its preferred type, run the shortest such job there.
    2. Otherwise (fallback) all GPUs are busy. Estimate when each visible
       GPU-heavy job would finish if it waited for a GPU: hand the GPUs out to
       the visible GPU-heavy jobs in Greedy's order (shortest first), each job
       taking the GPU that frees up first. So a job waits not only for the
       running jobs (``machine_time_to_completion``) but also for the shorter
       GPU-heavy jobs ahead of it. For the shortest job this estimate is simply
       ``min_gpu_ttc + gpu_runtime``.
    3. Scan the GPU-heavy jobs in that same order and put the first one whose
       CPU finish time ``cpu_runtime = ceil(exec * cpu_factor)`` is strictly
       sooner than its estimated GPU finish time on the lowest-index idle CPU.
    4. If no job passes the test, WAIT.

    ``cpu_factor`` / ``gpu_factor`` are the env's ``runtime_factors`` for a
    GPU-heavy job on a CPU / GPU (static cluster configuration, read once).
    With the default factor 1.0 there is no slowdown, so a GPU-heavy job takes
    any idle CPU whenever all GPUs are busy; with factor 3.0 (scenarios
    ``slow_misallocation`` and ``realistic``) a job moves to a CPU only when the
    GPU queue in front of it is long. The policy optimizes finish time, not
    reward, so it ignores the misallocation penalty. Jobs beyond the 10 visible
    slots are not seen, so the estimated GPU wait can only be too short, which
    errs on the side of waiting for the GPU.
    """

    name = "SmartGreedy"

    def __init__(self, env, verbose: bool = False) -> None:
        super().__init__(env, verbose)
        self.cpu_factor = float(env.runtime_factors[(JOB_TYPE_GPU_HEAVY, MACHINE_CPU)])
        self.gpu_factor = float(env.runtime_factors[(JOB_TYPE_GPU_HEAVY, MACHINE_GPU)])
        self.gpu_indices = [
            m for m in range(self.n_machines) if self.machine_types[m] == MACHINE_GPU
        ]

    @staticmethod
    def _runtime(exec_time: float, factor: float) -> int:
        """Same rounding as the simulator: ceil(exec * factor), at least 1 step."""
        return max(1, math.ceil(exec_time * factor - 1e-9))

    def _gpu_finish_estimates(self, obs: dict, gpu_jobs: list[int]) -> list[float]:
        """Estimated GPU finish time of each job in ``gpu_jobs`` (already in order).

        Every job, in turn, takes the GPU that becomes free first and keeps it
        busy for its GPU runtime.
        """
        gpu_free = [float(obs["machine_time_to_completion"][g]) for g in self.gpu_indices]
        estimates = []
        for job in gpu_jobs:
            first = min(range(len(gpu_free)), key=lambda i: gpu_free[i])
            finish = gpu_free[first] + self._runtime(float(obs["job_exec_time"][job]), self.gpu_factor)
            gpu_free[first] = finish
            estimates.append(finish)
        return estimates

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs:
            return self._wait("queue is empty")
        if not machines:
            return self._wait("no idle machine")

        # Rule 1: plain Greedy.
        pair = self._shortest_matching_pair(obs, jobs, machines)
        if pair is not None:
            return self._assign(obs, *pair)

        # Rules 2-3: fallback of a GPU-heavy job onto an idle CPU.
        idle_cpus = [m for m in machines if self.machine_types[m] == MACHINE_CPU]
        gpu_jobs = sorted(
            (j for j in jobs if int(obs["job_type"][j]) == JOB_TYPE_GPU_HEAVY),
            key=lambda j: obs["job_exec_time"][j],
        )
        if idle_cpus and gpu_jobs and self.gpu_indices:
            estimates = self._gpu_finish_estimates(obs, gpu_jobs)
            for job, gpu_finish in zip(gpu_jobs, estimates):
                cpu_finish = self._runtime(float(obs["job_exec_time"][job]), self.cpu_factor)
                if cpu_finish < gpu_finish:
                    self._log(
                        f"[Fallback] job {job} finishes at +{cpu_finish} on a CPU vs "
                        f"+{gpu_finish:g} waiting for a GPU"
                    )
                    return self._assign(obs, job, idle_cpus[0])
            return self._wait("waiting for a GPU is faster than the CPU slowdown for every job")
        return self._wait("no idle machine matches any visible job type")


class EASYBackfillPolicy(BasePolicy):
    """EASY (Extensible Argonne Scheduling System) Backfilling.

    Rules, applied at every step:
    1. The Head-of-Line (HOL) job is the oldest visible job in the queue (job 0).
    2. If an idle machine compatible with HOL is available, assign HOL to it immediately.
    3. If HOL cannot run now (all compatible machines are busy):
       a. Reserve the earliest completion time T_res among HOL's compatible machines.
       b. Scan subsequent visible jobs (in FIFO order). A candidate job may be
          backfilled onto an idle compatible machine if running it does not delay
          HOL's reservation:
          - Either the idle machine's type is different from what HOL needs (so it
            does not compete for HOL's processors), OR
          - The candidate job's execution time <= T_res (it completes before HOL's
            reservation begins).
    4. If no candidate job can be backfilled, WAIT for a machine to free up.

    Behaviour with single-machine jobs (important for the report): every job
    in this simulator needs exactly one machine. So whenever *any* machine
    compatible with HOL is idle, Step 2 already runs HOL there. Step 3 is
    reached only when every idle machine is of the type HOL does *not* need,
    so ``not self._compatible(hol_type, machine)`` is always True and the
    ``cand_exec <= t_res`` test never decides anything: backfilling just puts
    the oldest job that fits onto an idle machine of the other type. The net
    effect is "run the oldest visible job that has an idle compatible
    machine", i.e. EASY behaves exactly like a type-aware FIFO here
    (``tests/test_baselines.py`` checks this decision by decision). The
    reservation logic only matters once jobs can request several machines.

    Limitation with ``runtime_factors``: the reservation time ``t_res`` comes from
    the machines' real remaining times (always exact), but a candidate's runtime
    is compared as the nominal ``job_exec_time`` the policy sees. That is exact
    whenever jobs run on their preferred machine type at factor 1.0, which is the
    case in every preset of ``sim_env/scenarios.py`` (only GPU-heavy-on-CPU is
    slowed, and EASY never places a job there). It would be approximate if a
    preferred pairing were given a factor other than 1.0.
    """

    name = "EASY"

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs:
            return self._wait("queue is empty")
        if not machines:
            return self._wait("no idle machine")

        # Step 1: Check Head-of-Line (HOL) job (oldest visible job)
        hol_job = jobs[0]
        hol_type = int(obs["job_type"][hol_job])

        for machine in machines:
            if self._compatible(hol_type, machine):
                return self._assign(obs, hol_job, machine)

        # Step 2: HOL cannot run now. Compute reservation time T_res
        hol_compat_machines = [
            m for m in range(self.n_machines) if self._compatible(hol_type, m)
        ]
        if not hol_compat_machines:
            return self._wait("no machine compatible with HOL job")

        t_res = min(float(obs["machine_time_to_completion"][m]) for m in hol_compat_machines)

        # Step 3: Backfilling - scan remaining visible jobs in FIFO order
        for candidate in jobs[1:]:
            cand_type = int(obs["job_type"][candidate])
            cand_exec = float(obs["job_exec_time"][candidate])

            for machine in machines:
                if not self._compatible(cand_type, machine):
                    continue

                # EASY condition: does not delay HOL
                does_not_delay = (not self._compatible(hol_type, machine)) or (cand_exec <= t_res)
                if does_not_delay:
                    self._log(
                        f"[Backfill] HOL job {hol_job} reserved at t_res={t_res:g}; "
                        f"backfilling job {candidate} on {self._machine_name(machine)}"
                    )
                    return self._assign(obs, candidate, machine)

        # Step 4: No eligible job can backfill without delaying HOL
        return self._wait(f"HOL job {hol_job} waiting for reservation (t_res={t_res:g})")


class RandomValidPolicy(BasePolicy):
    """Pick uniformly at random among the valid actions (lower-bound baseline).

    Valid actions are every (visible job, idle machine) pair plus WAIT, all with
    the same probability. It ignores job types and runtimes, so it often
    misallocates. The random stream is re-created from ``seed`` in ``reset()``,
    so each episode behaves the same no matter which episodes ran before.
    """

    name = "Random"

    def __init__(self, env, verbose: bool = False, seed: int = 0) -> None:
        super().__init__(env, verbose)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        super().reset()
        self._rng = np.random.default_rng(self.seed)

    def _choose(self, obs: dict) -> int:
        valid = [
            (job, machine)
            for job in self._visible_jobs(obs)
            for machine in self._free_machines(obs)
        ]
        # WAIT is one more equally likely option.
        pick = int(self._rng.integers(len(valid) + 1))
        if pick == len(valid):
            return self._wait(f"random pick among {len(valid)} assignments + WAIT")
        job, machine = valid[pick]
        return self._assign(obs, job, machine)
