"""Baseline scheduling policies: FIFO, SJF, Greedy, EASY Backfilling and a random one.

All of them only choose among visible jobs and idle machines, so any
assignment they return is valid. FIFO and SJF are work-conserving: they
return WAIT only when no assignment is possible. ``RandomValidPolicy`` is the
lower bound a learned agent must clearly beat.
"""

from __future__ import annotations

import numpy as np

from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY,
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
    MACHINE_GPU,
)

from agents.base_policy import BasePolicy

# The machine type that each job type should run on.
PREFERRED_MACHINE = {JOB_TYPE_CPU_HEAVY: MACHINE_CPU, JOB_TYPE_GPU_HEAVY: MACHINE_GPU}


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

    def __init__(self, env, verbose: bool = False) -> None:
        super().__init__(env, verbose)
        present = set(int(t) for t in self.machine_types)
        # Job types whose preferred machine type does not exist in this cluster.
        self.unplaceable_types = {
            job_type
            for job_type, machine_type in PREFERRED_MACHINE.items()
            if machine_type not in present
        }

    def _compatible(self, job_type: int, machine_index: int) -> bool:
        if job_type in self.unplaceable_types:
            return True
        return int(self.machine_types[machine_index]) == PREFERRED_MACHINE[job_type]

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs:
            return self._wait("queue is empty")
        if not machines:
            return self._wait("no idle machine")

        # Scan jobs from shortest to longest; sorted() is stable, so equal
        # exec times keep queue order (oldest first).
        for job in sorted(jobs, key=lambda j: obs["job_exec_time"][j]):
            job_type = int(obs["job_type"][job])
            for machine in machines:
                if self._compatible(job_type, machine):
                    return self._assign(obs, job, machine)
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

    Limitation with ``runtime_factors``: the reservation time ``t_res`` comes from
    the machines' real remaining times (always exact), but a candidate's runtime
    is compared as the nominal ``job_exec_time`` the policy sees. That is exact
    whenever jobs run on their preferred machine type at factor 1.0, which is the
    case in every preset of ``sim_env/scenarios.py`` (only GPU-heavy-on-CPU is
    slowed, and EASY never places a job there). It would be approximate if a
    preferred pairing were given a factor other than 1.0.
    """

    name = "EASY"

    def __init__(self, env, verbose: bool = False) -> None:
        super().__init__(env, verbose)
        present = set(int(t) for t in self.machine_types)
        self.unplaceable_types = {
            job_type
            for job_type, machine_type in PREFERRED_MACHINE.items()
            if machine_type not in present
        }

    def _compatible(self, job_type: int, machine_index: int) -> bool:
        if job_type in self.unplaceable_types:
            return True
        return int(self.machine_types[machine_index]) == PREFERRED_MACHINE[job_type]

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
