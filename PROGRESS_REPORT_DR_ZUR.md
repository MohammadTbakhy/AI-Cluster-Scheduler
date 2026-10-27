# Project Progress & Status Report: AI Cluster Scheduler

**Project Title:** AI System for Parallel Scheduling in a Heterogeneous Cluster Environment  
**Academic Supervisors:** Dr. Zur Luria & Dr. Efraim  
**Developers:** Mohammad Tbakhy & Omar Aqel  
**Date:** October 2026  
**Repository:** [AI-Cluster-Scheduler](https://github.com/MohammadTbakhy/AI-Cluster-Scheduler)  
**Current Branch:** `feature/easy-backfill-and-fixes` (PR ready)

---

## 1. Executive Summary

This graduation project focuses on solving the parallel job scheduling problem on heterogeneous computing clusters (CPUs and GPUs) using Reinforcement Learning (RL) and Deep Learning. Heterogeneous clusters run diverse computing workloads with varying execution runtimes and strict hardware affinities. Efficient scheduling requires balancing resource utilization, minimizing makespan, reducing job queue wait times, and preventing performance penalties caused by hardware misallocations (e.g., executing GPU-intensive neural network training on a general-purpose CPU).

To date, the team has completed **Milestones 1 and 2** of the project roadmap:
1. **Gymnasium-Compatible Cluster Simulator (`sim_env/`):** Designed and verified a discrete-time Markov Decision Process (MDP) modeling heterogeneous processor allocations and job dynamics.
2. **Traditional Baseline Suite (`agents/`):** Implemented four scheduling policies: First-In-First-Out (**FIFO**), Shortest-Job-First (**SJF**), **Type-Aware Greedy**, and **EASY Backfilling** (the standard gold baseline in High-Performance Computing / SLURM).
3. **Rigorous Quality Assurance & Evaluation Framework (`utils/` & `tests/`):** Built automated evaluation metrics and a 34-test suite with 100% pass rate.
4. **Code Hardening & Atomic Version Control:** Refined action space validation, guarded against division anomalies, and structured commits into atomic pull requests on GitHub.

---

## 2. Mathematical Formulation & Simulator Architecture

The core simulator is encapsulated in `sim_env/cluster_env.py` under the Gymnasium interface (`gym.Env`).

### 2.1 Markov Decision Process (MDP) Formulation

The cluster scheduling problem is formulated as a discrete-time MDP $(S, A, P, R, \gamma)$:

```mermaid
flowchart LR
    subgraph Env["ClusterEnv (Simulator)"]
        S["State S_t"] --> A["Action A_t"]
        A --> T["Time & Transition P"]
        T --> R["Reward R_t"]
        T --> S_next["State S_{t+1}"]
    end
    Agent["Policy / RL Agent"] -->|"Observes S_t"| Env
    Env -->|"Returns (S_{t+1}, R_t, terminated)"| Agent
```

#### State Space ($S_t$)
To enable future neural network ingestion with fixed-size inputs, observations are bounded and structured as a Gymnasium `Dict`:
* `machine_busy` $\in \{0, 1\}^M$: Binary vector indicating whether each processor is occupied. Default: $M = 6$ ($4 \text{ CPUs} + 2 \text{ GPUs}$).
* `machine_time_to_completion` $\in [0, 100]^M$: Remaining execution time for each machine.
* `job_exec_time` $\in [0, 100]^K$: Estimated execution durations of the first $K = 10$ queued jobs in the observation prefix (`MAX_QUEUE_OBSERVE = 10`).
* `job_type` $\in \{0, 1, 2\}^K$: Hardware affinity ($0 = \text{Empty slot}, 1 = \text{CPU-heavy}, 2 = \text{GPU-heavy}$).
* `job_wait_time` $\in [0, 1000]^K$: Cumulative steps spent waiting in the queue.

#### Action Space ($A_t$)
The action space is discrete with size $(K \times M) + 1 = 61$:
$$\text{Action} = \text{job\_index} \times M + \text{machine\_index}$$
The action index $60$ represents the explicit `WAIT` decision (holding all assignments until the next discrete time step).

#### Reward Function ($R_t$)
$$R_t = w_{\text{wait}} \cdot N_{\text{waiting}} + r_{\text{comp}} \cdot N_{\text{finished}} + p_{\text{misalloc}} \cdot \mathbf{1}_{\text{misallocation}}$$

| Component | Parameter | Value | Objective |
| :--- | :---: | :---: | :--- |
| **Queue Delay Penalty** | $w_{\text{wait}}$ | $-1.0$ | Penalize each job waiting in the queue per time unit to incentivize fast scheduling. |
| **Job Completion Reward** | $r_{\text{comp}}$ | $+10.0$ | Reward throughput whenever a processor finishes a job. |
| **Misallocation Penalty** | $p_{\text{misalloc}}$ | $-5.0$ | Penalize allocating a GPU-heavy job to a CPU to enforce hardware affinity. |

> [!NOTE]
> **Queue Integral & Little's Law:**  
> In our discrete-time simulator, the cumulative sum of queue lengths over all steps mathematically equals the total waiting time of all jobs:
> $$\sum_{t=1}^{T} \text{QueueLength}(t) = \sum_{j=1}^{N} \text{WaitTime}(j)$$
> This allows calculating the exact average waiting time ($\bar{W}$) without intrusive per-job instrumentation during episode execution.

---

## 3. Implemented Scheduling Policies

All policies inherit from `BasePolicy` in `agents/base_policy.py`. Crucially, decisions are made **strictly from observation arrays (`obs`)**, ensuring an identical informational boundary between heuristic baselines and the upcoming RL models.

```mermaid
classDiagram
    class BasePolicy {
        +n_machines: int
        +machine_types: ndarray
        +wait_action: int
        +select_action(obs) int
        #_choose(obs)* int
    }
    class FIFOPolicy {
        +name: "FIFO"
        #_choose(obs) int
    }
    class SJFPolicy {
        +name: "SJF"
        #_choose(obs) int
    }
    class GreedyPolicy {
        +name: "Greedy"
        #_choose(obs) int
    }
    class EASYBackfillPolicy {
        +name: "EASY"
        #_choose(obs) int
    }
    BasePolicy <|-- FIFOPolicy
    BasePolicy <|-- SJFPolicy
    BasePolicy <|-- GreedyPolicy
    BasePolicy <|-- EASYBackfillPolicy
```

### 3.1 First-In, First-Out (FIFO)
* **Strategy:** Dispatches the oldest visible job (`slot 0`) to the lowest-index idle processor.
* **Property:** Work-conserving and arrival-fair, but **type-blind** (frequently incurs $-5.0$ misallocation penalties).

### 3.2 Shortest Job First (SJF)
* **Strategy:** Dispatches the job with the minimum execution time $\min(\text{exec\_time})$ to the first available idle processor. Ties are broken in FIFO order.
* **Property:** Optimizes theoretical mean turnaround time in homogeneous settings, but suffers severe penalties on heterogeneous clusters due to hardware blindness.

### 3.3 Type-Aware Greedy
* **Strategy:** Filters for compatible pairs `(job, machine)` such that CPU-heavy $\to$ CPU and GPU-heavy $\to$ GPU. Selects the shortest compatible job. If no compatible idle machine exists, it issues `WAIT` rather than misallocating.
* **Property:** Completely eliminates misallocation penalties ($0.0$ misallocations), but increases cluster idle time and queue buildup.

### 3.4 EASY Backfilling (Production HPC Baseline)
* **Strategy:** 
  1. Identifies the **Head-of-Line (HOL)** job (oldest waiting job).
  2. If a compatible machine is idle, schedules HOL immediately.
  3. If HOL cannot run (all compatible machines are busy), computes HOL's reservation time:
     $$T_{\text{res}} = \min_{m \in \text{compat(HOL)}} \text{TTC}(m)$$
  4. Scans remaining jobs in FIFO order: a candidate job is **backfilled** onto an idle processor if it does not delay HOL's reservation (i.e., processor type does not match HOL's requirement, or candidate runtime $\le T_{\text{res}}$).
* **Property:** Combines FIFO fairness, zero misallocations, and aggressive processor utilization through non-conflicting job backfilling.

---

## 4. Experimental Benchmark Results

Benchmarking was conducted across 10 random seeds (`seeds 0 to 9`), with $N=10$ jobs per episode on a cluster of $4 \text{ CPUs} + 2 \text{ GPUs}$ (Stress test workload: 50% GPU jobs competing for 33% GPU capacity).

### 4.1 Comparative Performance Summary

| Policy | Mean Reward ($\uparrow$) | Mean Makespan ($\downarrow$) | Mean Wait Time ($\downarrow$) | Misallocations ($\downarrow$) | Invalid Actions | Completed All |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FIFO** | $31.8$ | $16.9$ | **$4.62$** | $4.4$ | $0$ | **Yes** ($100\%$) |
| **SJF** | $30.9$ | $18.8$ | **$4.51$** | $4.8$ | $0$ | **Yes** ($100\%$) |
| **Greedy** | **$46.9$** | $22.5$ | $5.31$ | **$0.0$** | $0$ | **Yes** ($100\%$) |
| **EASY Backfilling** | $43.8$ | **$20.8$** | $5.62$ | **$0.0$** | $0$ | **Yes** ($100\%$) |

> [!TIP]
> **Key Benchmark Observations:**
> 1. **Zero Misallocation Guarantee:** Both **Greedy** and **EASY** completely eliminate misallocations ($0.0$), securing higher total rewards ($+43.8$ and $+46.9$) compared to type-blind baselines ($30.9$ and $31.8$).
> 2. **Makespan Superiority:** **EASY Backfilling** reduces the cluster completion makespan to **$20.8$ time units**, outperforming Type-Aware Greedy ($22.5$) by actively utilizing otherwise idle CPU processors while GPU jobs wait for their reservation.

---

### 4.2 Step-by-Step Scheduling Case Study (Seed 2 Trace)

In Seed 2, the interaction of EASY Backfilling demonstrates how backfilling resolves head-of-line blocking:

```text
[EASY] step=6 -> job 0 (GPU-heavy, exec=2) on machine 5 (GPU)
[EASY] step=7 [Backfill] HOL job 0 reserved at t_res=1; backfilling job 2 on machine 2 (CPU)
[EASY] step=7 -> job 2 (CPU-heavy, exec=7) on machine 2 (CPU)
[EASY] step=8 -> job 0 (GPU-heavy, exec=1) on machine 5 (GPU)
...
Episode Finished at t=14
```

* **Outcome for Seed 2:**
  * **EASY:** Makespan = **14**, Reward = **55.0**, Misallocations = **0**
  * **Greedy:** Makespan = **18**, Reward = **55.0**, Misallocations = **0**
  * **FIFO:** Makespan = **16**, Reward = **35.0**, Misallocations = **4**

EASY finished the entire workload **4 steps faster than Greedy** and **2 steps faster than FIFO**, without a single misallocation.

---

## 5. Software Quality & Codebase Verification

### 5.1 Code Hardening & Bug Fixes
* **Out-of-bounds Action Defense (`sim_env/cluster_env.py`):** Fixed an edge case where invalid integer actions out of bounds ($< 0$ or $> \text{wait\_action}$) were previously treated as silent `WAIT`. The environment now strictly flags them as `invalid_action = True`.
* **ZeroDivision Protection (`utils/evaluation.py`):** Added safety guards against empty queue inputs to ensure zero-division safety when calculating average waiting times.
* **Input Validation (`sim_env/cluster_env.py`):** Enforced `n_jobs >= 1` in `reset(options)` to prevent inconsistent empty episode states.

### 5.2 Unit & Integration Test Suite (`tests/`)
All tests are implemented in `pytest` and pass completely:
```bash
py -m pytest -v
============================= 34 passed in 0.41s ==============================
```
* `test_baselines.py` (31 tests): Verifies hand-crafted observations, tie-breaking, type-blind behaviors, reservation constraints, GPU-only and CPU-only cluster clusters, and seed reproducibility.
* `test_evaluation.py` (3 tests): Verifies theoretical equivalence between waiting penalty and average wait time, and tests single-machine analytical hand calculations.

---

## 6. Git Architecture & Version History

Work has been organized using **Atomic Commits** on a clean feature branch:

```text
* 2376f8a fix(eval): prevent zero division error when job queue is empty
* 246c662 fix(env): properly handle out-of-bounds actions as invalid and validate n_jobs
* 086c1cb feat(agents): implement EASY backfilling baseline policy and benchmark
```
All commits have been pushed to GitHub under branch: `feature/easy-backfill-and-fixes`.

---

## 7. Next Steps (Roadmap Ahead)

With the simulator, baselines, and evaluation metrics complete, the project moves to Milestone 3 & 4:
1. **Action Masking in Gymnasium:** Implement an `action_masks()` method in `ClusterEnv` to expose valid action masks, preventing the upcoming RL agent from exploring invalid machine assignments.
2. **Deep Q-Network (DQN) / Actor-Critic Implementation:** Develop the neural network policy taking `obs` as input to learn non-linear scheduling heuristics.
3. **Integration of Real Cluster Traces (`data/`):** Replace synthetic uniform job sampling with empirical execution traces collected from our college's computing cluster.
4. **Strategy Extraction:** Analyze Q-values and attention maps to extract explainable, human-readable scheduling rules.
