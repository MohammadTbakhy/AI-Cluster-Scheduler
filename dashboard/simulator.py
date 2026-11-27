"""Simulation engine and policy wrappers for interactive dashboard visualization.

Executes ClusterEnv (v2) episodes across named scenarios, hooks into every step,
and builds detailed snapshots of machines, queues, Gantt intervals, and live
performance metrics using exact per-job records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

from agents.baselines import (
    EASYBackfillPolicy,
    FIFOPolicy,
    GreedyPolicy,
    RandomValidPolicy,
    SJFPolicy,
    SmartGreedyPolicy,
)
from agents.rl_agent import DEFAULT_MODEL_PATH, RLAgentPolicy
from sim_env.cluster_env import (
    JOB_TYPE_CPU_HEAVY,
    JOB_TYPE_EMPTY,
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
    MACHINE_GPU,
    MAX_QUEUE_OBSERVE,
)
from sim_env.scenarios import make_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RL_POLICY_LABEL = "RL Agent (MaskablePPO)"

JOB_TYPE_NAMES = {
    JOB_TYPE_EMPTY: "Empty",
    JOB_TYPE_CPU_HEAVY: "CPU-heavy",
    JOB_TYPE_GPU_HEAVY: "GPU-heavy",
}

MACHINE_TYPE_NAMES = {
    MACHINE_CPU: "CPU",
    MACHINE_GPU: "GPU",
}

BASE_POLICIES = {
    "EASY Backfilling": EASYBackfillPolicy,
    "Type-Aware Greedy": GreedyPolicy,
    "Smart Greedy (cost-aware)": SmartGreedyPolicy,
    "SJF (Shortest Job First)": SJFPolicy,
    "FIFO (First In First Out)": FIFOPolicy,
    "Random Valid Policy": RandomValidPolicy,
}


def _resolve_model_path(model_path: str | Path = DEFAULT_MODEL_PATH) -> Optional[Path]:
    """Locate the trained RL model file relative to CWD or repository root."""
    candidate = Path(model_path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        root_candidate = PROJECT_ROOT / candidate
        if root_candidate.is_file():
            return root_candidate
    return None


def get_available_policies(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Return available policies, including MaskablePPO when a trained model exists."""
    policies = dict(BASE_POLICIES)
    resolved = _resolve_model_path(model_path)
    if resolved is not None:
        policies[RL_POLICY_LABEL] = partial(RLAgentPolicy, model_path=resolved)
    return policies


AVAILABLE_POLICIES = get_available_policies()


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
    action_type: str  # "INIT", "ASSIGN", "WAIT", "INVALID"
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
    total_jobs_arrived: int
    total_misallocations: int
    invalid_actions: int
    avg_wait_time: float


@dataclass
class SimulationResult:
    policy_name: str
    scenario_name: str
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
    scenario_name: str = "default",
    seed: int = 0,
    n_cpus: int = 4,
    n_gpus: int = 2,
    n_jobs: Optional[int] = None,
) -> SimulationResult:
    """Run an instrumented simulation of a policy on ClusterEnv (v2)."""
    overrides = {"n_cpus": n_cpus, "n_gpus": n_gpus}
    env = make_env(scenario_name, **overrides)

    policy_cls = AVAILABLE_POLICIES.get(policy_name, EASYBackfillPolicy)
    policy = policy_cls(env)

    options = {"n_jobs": n_jobs} if n_jobs is not None else None
    obs, info = env.reset(seed=seed, options=options)
    policy.reset()

    machine_names = [
        f"CPU {i}" if env.machine_types[i] == MACHINE_CPU else f"GPU {i}"
        for i in range(env.n_machines)
    ]

    def get_machine_states() -> List[MachineState]:
        states = []
        for i in range(env.n_machines):
            m_type = int(env.machine_types[i])
            is_busy = bool(env._machine_busy[i])
            ttc = float(env._machine_ttc[i])
            active = env._running_jobs.get(i)
            if is_busy and active is not None:
                is_mis = (
                    active["job_type"] == JOB_TYPE_GPU_HEAVY
                    and m_type == MACHINE_CPU
                )
                states.append(
                    MachineState(
                        index=i,
                        name=machine_names[i],
                        machine_type=m_type,
                        type_name=MACHINE_TYPE_NAMES[m_type],
                        is_busy=True,
                        ttc=ttc,
                        total_exec=float(active["run_time"]),
                        job_id=int(active["id"]),
                        job_type_name=JOB_TYPE_NAMES[active["job_type"]],
                        is_misallocated=is_mis,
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
                    )
                )
        return states

    def get_queue_snapshot() -> List[JobInfo]:
        return [
            JobInfo(
                job_id=int(j["id"]),
                job_type=int(j["job_type"]),
                job_type_name=JOB_TYPE_NAMES.get(int(j["job_type"]), "Unknown"),
                exec_time=float(j["exec_time"]),
                wait_time=float(j["wait_time"]),
                is_observed=i < MAX_QUEUE_OBSERVE,
            )
            for i, j in enumerate(env.job_queue)
        ]

    def build_step_gantt() -> List[GanttRecord]:
        records: List[GanttRecord] = []
        for j in env.job_records():
            if j["start_time"] is None:
                continue
            m_idx = int(j["machine"])
            is_mis = (
                j["job_type"] == JOB_TYPE_GPU_HEAVY
                and env.machine_types[m_idx] == MACHINE_CPU
            )
            is_active = j["finish_time"] is None
            end_t = float(j["start_time"] + j["run_time"]) if is_active else float(j["finish_time"])
            records.append(
                GanttRecord(
                    job_id=int(j["id"]),
                    machine_index=m_idx,
                    machine_name=machine_names[m_idx],
                    machine_type=MACHINE_TYPE_NAMES[env.machine_types[m_idx]],
                    job_type_name=JOB_TYPE_NAMES[j["job_type"]],
                    start_time=float(j["start_time"]),
                    end_time=end_t,
                    duration=float(j["run_time"]),
                    wait_time=float(j["start_time"] - j["arrival_time"]),
                    is_misallocated=is_mis,
                    is_active=is_active,
                )
            )
        return records

    def compute_current_avg_wait() -> float:
        records = env.job_records()
        if not records:
            return 0.0
        waits = [
            (j["start_time"] if j["start_time"] is not None else env.sim_time) - j["arrival_time"]
            for j in records
        ]
        return sum(waits) / len(waits)

    snapshots: List[StepSnapshot] = []
    total_reward = 0.0
    misallocations = 0
    invalid_actions = 0

    snapshots.append(
        StepSnapshot(
            step_index=0,
            sim_time=0,
            action_code=-1,
            action_type="INIT",
            action_desc=f"Initial state ({scenario_name} scenario, queue={len(env.job_queue)})",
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
            total_jobs_arrived=len(env.job_records()),
            total_misallocations=0,
            invalid_actions=0,
            avg_wait_time=0.0,
        )
    )

    terminated = truncated = False
    step_num = 0

    while not (terminated or truncated):
        step_num += 1
        action = policy.select_action(obs)
        job_idx, machine_idx = env.decode_action(action)

        if action == env.wait_action:
            action_type = "WAIT"
            action_desc = "WAIT: Holding allocations, advancing 1 tick"
        elif not env.action_masks()[action]:
            action_type = "INVALID"
            action_desc = f"INVALID: Blocked by action mask (action={action})"
        else:
            target_job = env.job_queue[job_idx]
            is_mis = (
                target_job["job_type"] == JOB_TYPE_GPU_HEAVY
                and env.machine_types[machine_idx] == MACHINE_CPU
            )
            factor = env.runtime_factors[(target_job["job_type"], int(env.machine_types[machine_idx]))]
            slowdown_tag = f" [⚠️ {factor:g}x SLOWDOWN]" if factor > 1.0 else ""
            misalloc_tag = " [⚠️ MISALLOCATION: GPU on CPU]" if is_mis else ""
            action_type = "ASSIGN"
            action_desc = (
                f"Assigned Job #{target_job['id']} "
                f"({JOB_TYPE_NAMES[target_job['job_type']]}, nom={target_job['exec_time']:.0f}s) "
                f"➔ {machine_names[machine_idx]}{misalloc_tag}{slowdown_tag}"
            )

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        misallocations += int(info["misallocated"])
        invalid_actions += int(info["invalid_action"])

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

        snapshots.append(
            StepSnapshot(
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
                total_jobs_arrived=len(env.job_records()),
                total_misallocations=misallocations,
                invalid_actions=invalid_actions,
                avg_wait_time=compute_current_avg_wait(),
            )
        )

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

    total_jobs_count = len(env.job_records())

    return SimulationResult(
        policy_name=policy_name,
        scenario_name=scenario_name,
        seed=seed,
        n_cpus=n_cpus,
        n_gpus=n_gpus,
        total_jobs=total_jobs_count,
        total_steps=step_num,
        makespan=int(env.sim_time),
        total_reward=float(total_reward),
        avg_wait=compute_current_avg_wait(),
        misallocations=misallocations,
        invalid_actions=invalid_actions,
        jobs_completed=int(info["jobs_completed"]),
        terminated=terminated,
        steps=snapshots,
        final_gantt=build_step_gantt(),
        time_series=time_series,
    )


def run_all_baselines(
    scenario_name: str = "default",
    seed: int = 0,
    n_cpus: int = 4,
    n_gpus: int = 2,
    n_jobs: Optional[int] = None,
    policies: Optional[List[str]] = None,
) -> Dict[str, SimulationResult]:
    """Run all policies on the exact same scenario, seed, and workload."""
    if policies is None:
        policies = list(AVAILABLE_POLICIES.keys())

    return {
        name: run_simulation(
            policy_name=name,
            scenario_name=scenario_name,
            seed=seed,
            n_cpus=n_cpus,
            n_gpus=n_gpus,
            n_jobs=n_jobs,
        )
        for name in policies
    }
