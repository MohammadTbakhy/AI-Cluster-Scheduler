"""Simulation engine and policy wrappers for interactive dashboard visualization.

Executes ClusterEnv episodes, hooks into every step, and builds detailed
snapshots of machines, queues, Gantt intervals, and live performance metrics
without modifying any core MDP logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from agents.base_policy import BasePolicy
from agents.baselines import (
    EASYBackfillPolicy,
    FIFOPolicy,
    GreedyPolicy,
    SJFPolicy,
)
from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY,
    JOB_TYPE_EMPTY,
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
    MACHINE_GPU,
    MAX_QUEUE_OBSERVE,
    ClusterEnv,
)

JOB_TYPE_NAMES = {
    JOB_TYPE_EMPTY: "Empty",
    JOB_TYPE_CPU_HEAVY: "CPU-heavy",
    JOB_TYPE_GPU_HEAVY: "GPU-heavy",
}

MACHINE_TYPE_NAMES = {
    MACHINE_CPU: "CPU",
    MACHINE_GPU: "GPU",
}


class RandomPolicy(BasePolicy):
    """Baseline policy that selects random valid assignments or waits."""

    name = "Random"

    def __init__(self, env, wait_prob: float = 0.15, verbose: bool = False) -> None:
        super().__init__(env, verbose=verbose)
        self.wait_prob = wait_prob

    def _choose(self, obs: dict) -> int:
        jobs = self._visible_jobs(obs)
        machines = self._free_machines(obs)
        if not jobs or not machines or np.random.rand() < self.wait_prob:
            return self._wait("random wait or no available resource")
        j = int(np.random.choice(jobs))
        m = int(np.random.choice(machines))
        return self._assign(obs, j, m)


AVAILABLE_POLICIES = {
    "EASY Backfilling": EASYBackfillPolicy,
    "Type-Aware Greedy": GreedyPolicy,
    "SJF (Shortest Job First)": SJFPolicy,
    "FIFO (First In First Out)": FIFOPolicy,
    "Random Policy": RandomPolicy,
}


@dataclass
class JobInfo:
    job_id: int
    job_type: int
    job_type_name: str
    exec_time: float
    wait_time: float
    is_observed: bool


@dataclass
class MachineState:
    index: int
    name: str
    machine_type: int
    type_name: str
    is_busy: bool
    ttc: float
    total_exec: float
    job_id: Optional[int] = None
    job_type_name: Optional[str] = None
    is_misallocated: bool = False


@dataclass
class GanttRecord:
    job_id: int
    machine_index: int
    machine_name: str
    machine_type: str
    job_type_name: str
    start_time: float
    end_time: float
    duration: float
    wait_time: float
    is_misallocated: bool
    is_active: bool = False


@dataclass
class StepSnapshot:
    step_index: int
    sim_time: int
    action_code: int
    action_type: str  # "ASSIGN", "WAIT", "INVALID"
    action_desc: str
    reward_this_step: float
    cumulative_reward: float
    machines: List[MachineState]
    queue: List[JobInfo]
    gantt_records: List[GanttRecord]
    cpu_utilization: float
    gpu_utilization: float
    cluster_utilization: float
    jobs_completed: int
    jobs_remaining: int
    total_misallocations: int
    invalid_actions: int
    avg_wait_time: float


@dataclass
class SimulationResult:
    policy_name: str
    seed: int
    n_cpus: int
    n_gpus: int
    total_jobs: int
    total_steps: int
    makespan: int
    total_reward: float
    avg_wait: float
    misallocations: int
    invalid_actions: int
    jobs_completed: int
    terminated: bool
    steps: List[StepSnapshot] = field(default_factory=list)
    final_gantt: List[GanttRecord] = field(default_factory=list)
    time_series: Dict[str, List[float]] = field(default_factory=dict)


def run_simulation(
    policy_name: str,
    seed: int = 0,
    n_cpus: int = 4,
    n_gpus: int = 2,
    n_jobs: int = 10,
    min_job_time: int = 1,
    max_job_time: int = 10,
) -> SimulationResult:
    """Run an instrumented simulation of a policy on ClusterEnv."""
    env = ClusterEnv(
        n_cpus=n_cpus,
        n_gpus=n_gpus,
        n_initial_jobs=n_jobs,
        min_job_time=min_job_time,
        max_job_time=max_job_time,
    )

    policy_cls = AVAILABLE_POLICIES.get(policy_name, EASYBackfillPolicy)
    policy = policy_cls(env)

    obs, info = env.reset(seed=seed, options={"n_jobs": n_jobs})
    policy.reset()

    # Assign stable job IDs to initial jobs for tracking
    for idx, job in enumerate(env.job_queue):
        job["job_id"] = idx

    machine_names = [
        f"CPU {i}" if env.machine_types[i] == MACHINE_CPU else f"GPU {i}"
        for i in range(env.n_machines)
    ]

    active_job_on_machine: List[Optional[Dict[str, Any]]] = [None] * env.n_machines
    completed_gantt_records: List[GanttRecord] = []

    def get_machine_states() -> List[MachineState]:
        states = []
        for i in range(env.n_machines):
            m_type = int(env.machine_types[i])
            is_busy = bool(env._machine_busy[i])
            ttc = float(env._machine_ttc[i])
            active = active_job_on_machine[i]
            if is_busy and active is not None:
                states.append(
                    MachineState(
                        index=i,
                        name=machine_names[i],
                        machine_type=m_type,
                        type_name=MACHINE_TYPE_NAMES[m_type],
                        is_busy=True,
                        ttc=ttc,
                        total_exec=float(active["exec_time"]),
                        job_id=active["job_id"],
                        job_type_name=JOB_TYPE_NAMES[active["job_type"]],
                        is_misallocated=active["is_misallocated"],
                    )
                )
            else:
                states.append(
                    MachineState(
                        index=i,
                        name=machine_names[i],
                        machine_type=m_type,
                        type_name=MACHINE_TYPE_NAMES[m_type],
                        is_busy=False,
                        ttc=0.0,
                        total_exec=0.0,
                        job_id=None,
                        job_type_name=None,
                        is_misallocated=False,
                    )
                )
        return states

    def get_queue_snapshot() -> List[JobInfo]:
        q = []
        for i, j_dict in enumerate(env.job_queue):
            q.append(
                JobInfo(
                    job_id=int(j_dict.get("job_id", i)),
                    job_type=int(j_dict["job_type"]),
                    job_type_name=JOB_TYPE_NAMES.get(int(j_dict["job_type"]), "Unknown"),
                    exec_time=float(j_dict["exec_time"]),
                    wait_time=float(j_dict["wait_time"]),
                    is_observed=i < MAX_QUEUE_OBSERVE,
                )
            )
        return q

    def build_step_gantt() -> List[GanttRecord]:
        records = list(completed_gantt_records)
        # Also include currently running jobs as active intervals up to sim_time
        for i in range(env.n_machines):
            active = active_job_on_machine[i]
            if active is not None and bool(env._machine_busy[i]):
                # Active job
                records.append(
                    GanttRecord(
                        job_id=active["job_id"],
                        machine_index=i,
                        machine_name=machine_names[i],
                        machine_type=MACHINE_TYPE_NAMES[env.machine_types[i]],
                        job_type_name=JOB_TYPE_NAMES[active["job_type"]],
                        start_time=float(active["start_time"]),
                        end_time=float(active["start_time"] + active["exec_time"]),
                        duration=float(active["exec_time"]),
                        wait_time=float(active["wait_time"]),
                        is_misallocated=active["is_misallocated"],
                        is_active=True,
                    )
                )
        return records

    # Step 0: Initial state before any action
    snapshots: List[StepSnapshot] = []
    total_reward = 0.0
    total_wait_integral = 0.0
    misallocations = 0
    invalid_actions = 0

    step_0 = StepSnapshot(
        step_index=0,
        sim_time=0,
        action_code=-1,
        action_type="INIT",
        action_desc="Initial state at episode start (Queue sampled, processors idle)",
        reward_this_step=0.0,
        cumulative_reward=0.0,
        machines=get_machine_states(),
        queue=get_queue_snapshot(),
        gantt_records=[],
        cpu_utilization=0.0,
        gpu_utilization=0.0,
        cluster_utilization=0.0,
        jobs_completed=0,
        jobs_remaining=len(env.job_queue),
        total_misallocations=0,
        invalid_actions=0,
        avg_wait_time=0.0,
    )
    snapshots.append(step_0)

    terminated = truncated = False
    step_num = 0

    while not (terminated or truncated):
        step_num += 1
        action = policy.select_action(obs)
        job_idx, machine_idx = env.decode_action(action)

        # Pre-execution capture
        action_type = "WAIT"
        action_desc = "WAIT (holding allocations for 1 tick)"
        allocated_job_data = None

        if action == env.wait_action:
            action_type = "WAIT"
            action_desc = "WAIT: No action taken, advancing time by 1 tick"
        elif (
            job_idx is None
            or machine_idx is None
            or job_idx >= len(env.job_queue)
            or machine_idx < 0
            or machine_idx >= env.n_machines
            or bool(env._machine_busy[machine_idx])
        ):
            action_type = "INVALID"
            action_desc = f"INVALID: Attempted invalid assignment (job {job_idx} -> machine {machine_idx})"
        else:
            target_job = env.job_queue[job_idx]
            is_misallocated = (
                target_job["job_type"] == JOB_TYPE_GPU_HEAVY
                and env.machine_types[machine_idx] == MACHINE_CPU
            )
            allocated_job_data = {
                "job_id": target_job["job_id"],
                "job_type": target_job["job_type"],
                "exec_time": target_job["exec_time"],
                "start_time": env.sim_time,
                "wait_time": target_job["wait_time"],
                "is_misallocated": is_misallocated,
            }
            active_job_on_machine[machine_idx] = allocated_job_data
            action_type = "ASSIGN"
            misalloc_tag = " [⚠️ MISALLOCATION: GPU on CPU]" if is_misallocated else ""
            action_desc = (
                f"Assigned Job #{target_job['job_id']} "
                f"({JOB_TYPE_NAMES[target_job['job_type']]}, {target_job['exec_time']:.0f}s) "
                f"➔ {machine_names[machine_idx]}{misalloc_tag}"
            )

        # Apply environment step
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        total_wait_integral += info["queue_length"]
        misallocations += int(info["misallocated"])
        invalid_actions += int(info["invalid_action"])

        # Check for newly completed jobs on processors
        for i in range(env.n_machines):
            active = active_job_on_machine[i]
            if active is not None and not bool(env._machine_busy[i]):
                # Finished this step
                completed_gantt_records.append(
                    GanttRecord(
                        job_id=active["job_id"],
                        machine_index=i,
                        machine_name=machine_names[i],
                        machine_type=MACHINE_TYPE_NAMES[env.machine_types[i]],
                        job_type_name=JOB_TYPE_NAMES[active["job_type"]],
                        start_time=float(active["start_time"]),
                        end_time=float(env.sim_time),
                        duration=float(active["exec_time"]),
                        wait_time=float(active["wait_time"]),
                        is_misallocated=active["is_misallocated"],
                        is_active=False,
                    )
                )
                active_job_on_machine[i] = None

        # Compute utilizations
        cpus_busy = sum(
            1
            for i in range(env.n_machines)
            if env.machine_types[i] == MACHINE_CPU and bool(env._machine_busy[i])
        )
        gpus_busy = sum(
            1
            for i in range(env.n_machines)
            if env.machine_types[i] == MACHINE_GPU and bool(env._machine_busy[i])
        )
        cpu_util = (cpus_busy / n_cpus * 100.0) if n_cpus > 0 else 0.0
        gpu_util = (gpus_busy / n_gpus * 100.0) if n_gpus > 0 else 0.0
        total_util = (cpus_busy + gpus_busy) / env.n_machines * 100.0

        current_avg_wait = total_wait_integral / n_jobs if n_jobs > 0 else 0.0

        snapshot = StepSnapshot(
            step_index=step_num,
            sim_time=int(env.sim_time),
            action_code=int(action),
            action_type=action_type,
            action_desc=action_desc,
            reward_this_step=float(reward),
            cumulative_reward=float(total_reward),
            machines=get_machine_states(),
            queue=get_queue_snapshot(),
            gantt_records=build_step_gantt(),
            cpu_utilization=cpu_util,
            gpu_utilization=gpu_util,
            cluster_utilization=total_util,
            jobs_completed=int(info["jobs_completed"]),
            jobs_remaining=len(env.job_queue),
            total_misallocations=misallocations,
            invalid_actions=invalid_actions,
            avg_wait_time=current_avg_wait,
        )
        snapshots.append(snapshot)

    # Time series compilation for charts
    time_series = {
        "step": [s.step_index for s in snapshots],
        "sim_time": [s.sim_time for s in snapshots],
        "cpu_util": [s.cpu_utilization for s in snapshots],
        "gpu_util": [s.gpu_utilization for s in snapshots],
        "cluster_util": [s.cluster_utilization for s in snapshots],
        "reward": [s.cumulative_reward for s in snapshots],
        "queue_len": [len(s.queue) for s in snapshots],
        "completed": [s.jobs_completed for s in snapshots],
    }

    final_avg_wait = (total_wait_integral / n_jobs) if n_jobs > 0 else 0.0

    return SimulationResult(
        policy_name=policy_name,
        seed=seed,
        n_cpus=n_cpus,
        n_gpus=n_gpus,
        total_jobs=n_jobs,
        total_steps=step_num,
        makespan=int(env.sim_time),
        total_reward=float(total_reward),
        avg_wait=float(final_avg_wait),
        misallocations=misallocations,
        invalid_actions=invalid_actions,
        jobs_completed=int(info["jobs_completed"]),
        terminated=terminated,
        steps=snapshots,
        final_gantt=completed_gantt_records,
        time_series=time_series,
    )


def run_all_baselines(
    seed: int = 0,
    n_cpus: int = 4,
    n_gpus: int = 2,
    n_jobs: int = 10,
    policies: Optional[List[str]] = None,
) -> Dict[str, SimulationResult]:
    """Run all policies on the exact same seed and workload for comparative analysis."""
    if policies is None:
        policies = [
            "EASY Backfilling",
            "Type-Aware Greedy",
            "SJF (Shortest Job First)",
            "FIFO (First In First Out)",
            "Random Policy",
        ]

    results = {}
    for name in policies:
        results[name] = run_simulation(
            policy_name=name,
            seed=seed,
            n_cpus=n_cpus,
            n_gpus=n_gpus,
            n_jobs=n_jobs,
        )
    return results
