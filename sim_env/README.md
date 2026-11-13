# Simulator and Algorithm Guide (MDP + ClusterEnv)

This document is separate from the project-level `README.md`. It explains the **algorithm** (Markov Decision Process) and **every part of the code** in `cluster_env.py`.

Related files:

| File | Role |
|------|------|
| `mdp_design.md` | Short MDP design (state, action, reward) |
| `cluster_env.py` | Gymnasium environment that runs the simulator |
| `scenarios.py` | Named, reproducible configurations (`default`, `high_load`, `gpu_bottleneck`, `slow_misallocation`, `online`, `realistic`), `make_env(name, **overrides)` and `split_seeds` for train/test seeds |
| `job_sources.py` | Where jobs come from: `SyntheticJobSource` (random, default) and `TraceJobSource` (replay a trace with arrival times) |
| `constants.py` | Job-type and machine-type encodings (re-exported by `cluster_env.py`) |
| This file | Detailed algorithm and code walkthrough |

---

## 1. Overview

The problem is scheduling jobs on a **heterogeneous** cluster (CPUs and GPUs). Jobs have different types:

- **CPU-heavy**: best matched to a CPU
- **GPU-heavy**: best matched to a GPU

At every time step the scheduler decides:

1. Which job from the queue to run
2. Which processor to run it on
3. Or whether to **Wait**

An agent learns from interaction: it observes a state, picks an action, receives a reward, and the state updates. That is the standard **reinforcement learning (RL)** loop.

---

## 2. Algorithm: Markov Decision Process (MDP)

An MDP is the mathematical model for an RL problem:

\[
(S,\; A,\; P,\; R,\; \gamma)
\]

| Symbol | Meaning in this project |
|--------|-------------------------|
| \(S\) | Cluster status plus the first 10 jobs in the queue |
| \(A\) | Assign a job to a processor, or wait |
| \(P\) | State transition inside `step()` (time advances, jobs finish) |
| \(R\) | Waiting penalty + completion reward + misallocation penalty + invalid-action penalty |
| \(\gamma\) | Discount factor (used later when training an agent, not inside the simulator) |

Markov property: the decision depends only on the current state, not on the full history. So \(S_t\) must contain everything the agent needs: which machines are busy, when they free up, and the attributes of the visible queued jobs.

Interaction loop:

```text
reset()  →  S_0
for each step t:
    agent chooses A_t from action_space
    environment runs step(A_t)
    returns: S_{t+1}, R_t, terminated, truncated, info
until the episode ends (empty queue and all machines idle)
```

### 2.1 State \(S_t\)

The agent does not see an unbounded cluster dump. It sees a **fixed-size** observation so it can later feed a neural network:

1. **Machine status** (`n_machines = n_cpus + n_gpus`)
   - Busy or available
   - Remaining time to completion (0 if idle)
2. **First 10 jobs in the queue**
   - Estimated execution time
   - Type: CPU-heavy, GPU-heavy, or empty slot
   - Waiting time so far

Why 10? To keep the observation dimension fixed. The internal queue can be longer; the agent only sees the prefix (`MAX_QUEUE_OBSERVE = 10`).

### 2.2 Action \(A_t\)

The action space is **discrete**:

- Assignment actions: every pair `(visible job index, machine index)`
- Last action: **WAIT** (no assignment this step)

Encoding:

```text
action = job_index * n_machines + machine_index
WAIT   = n_queue_visible * n_machines
```

Default cluster (4 CPUs + 2 GPUs = 6 machines, 10 visible jobs):

- Assignment actions = \(10 \times 6 = 60\)
- Wait action = `60`
- `action_space` size = **61**

Decoding in `decode_action`:

```text
job_index     = action // n_machines
machine_index = action %  n_machines
```

An **invalid** action (job does not exist, or the machine is busy) assigns nothing and time still advances, plus a small penalty of \(-2\) (`INVALID_ACTION_PENALTY`) so a learning agent stops repeating it. `env.action_masks()` (also `info["action_mask"]`) marks exactly the valid actions, so a masked agent such as `MaskablePPO` from `sb3-contrib` never picks an invalid one.

### 2.3 Reward \(R_t\)

Computed after the action and the time update:

\[
R_t = (-1)\times N_{\text{waiting}} \;+\; (+10)\times N_{\text{finished}} \;+\; (-5)\times \mathbf{1}_{\text{GPU-heavy on CPU}} \;+\; (-2)\times \mathbf{1}_{\text{invalid action}}
\]

| Term | Value | Purpose |
|------|-------|---------|
| Delay penalty | \(-1\) per job still in the queue | Reduce waiting time |
| Completion reward | \(+10\) per job that finishes this step | Encourage finishing work |
| Misallocation penalty | \(-5\) if a GPU-heavy job is placed on a CPU | Respect heterogeneity |
| Invalid-action penalty | \(-2\) if the action names a missing job or a busy machine | Stop wasting steps on impossible actions |

The four weights are constructor arguments whose defaults are the values above; other values are only for reward-shaping experiments.

A good policy fills idle machines, keeps the queue short, and avoids putting GPU-heavy work on CPUs.

### 2.4 Time transition (simulator dynamics)

Each `step` call is **one time unit**:

1. Try to apply the action (assign, wait, or ignore invalid)
2. \(t \leftarrow t + 1\)
3. For every busy machine: remaining time decreases by 1; if it hits 0 the machine becomes free (job finished)
4. For every job still in the queue: waiting time increases by 1
5. Compute reward
6. Check episode end

`terminated = True` when:

- the queue is empty, **and**
- no machine is busy

Safety against infinite waiting: if the step count exceeds `max_episode_steps` (default 1000), `truncated = True`.

---

## 3. Code structure in `cluster_env.py`

`ClusterEnv` subclasses `gymnasium.Env`. That is the standard RL environment API: `reset`, `step`, `observation_space`, `action_space`.

### 3.1 Constants at the top of the file

| Constant | Value | Meaning |
|----------|-------|---------|
| `MAX_QUEUE_OBSERVE` | 10 | Jobs the agent can see |
| `JOB_TYPE_EMPTY` | 0 | Empty observation slot |
| `JOB_TYPE_CPU_HEAVY` | 1 | CPU-heavy job |
| `JOB_TYPE_GPU_HEAVY` | 2 | GPU-heavy job |
| `MACHINE_CPU` / `MACHINE_GPU` | 0 / 1 | Processor type |
| `WAIT_PENALTY` | -1 | Per waiting job |
| `COMPLETION_REWARD` | +10 | Per finished job |
| `MISALLOCATION_PENALTY` | -5 | GPU-heavy on CPU |
| `INVALID_ACTION_PENALTY` | -2 | Missing job or busy machine |

### 3.2 `__init__`: building the environment

Default constructor arguments:

| Argument | Default | Role |
|----------|---------|------|
| `n_cpus` | 4 | Number of CPUs |
| `n_gpus` | 2 | Number of GPUs |
| `n_initial_jobs` | 10 | Queue size at `reset` |
| `min_job_time` / `max_job_time` | 1 / 10 | Random job runtime range |
| `max_exec_time` | 100 | Upper bound in the observation space for runtimes |
| `max_wait_time` | 1000 | Upper bound for waiting times in the observation |
| `max_queue_length` | 1000 | Upper bound for `queue_length` in the observation |
| `max_episode_steps` | 1000 | Truncation limit |
| `arrival_rate` | 0.0 | Mean new jobs per step (Poisson). 0 = fixed queue, as before |
| `max_arrivals` | `None` | Cap on new jobs per episode; required when `arrival_rate > 0` |
| `runtime_factors` | `None` | `{(job_type, machine_type): factor}` runtime multipliers. Default 1.0 everywhere |
| `wasted_gpu_penalty` | 0.0 | Reward (<= 0) when a CPU-heavy job is placed on a GPU. 0 = off |
| `wait_penalty` | -1.0 | Reward per job waiting in the queue each step (must be <= 0). Default = `WAIT_PENALTY` |
| `completion_reward` | 10.0 | Reward per job finished this step. Default = `COMPLETION_REWARD` |
| `misallocation_penalty` | -5.0 | Reward when a GPU-heavy job is placed on a CPU (must be <= 0). Default = `MISALLOCATION_PENALTY` |
| `invalid_action_penalty` | -2.0 | Reward when the action is invalid (must be <= 0; 0 turns it off). Default = `INVALID_ACTION_PENALTY` |
| `job_source` | `None` | A `JobSource` to take jobs from. `None` builds a `SyntheticJobSource` from `n_initial_jobs`, `min_job_time`, `max_job_time`, `arrival_rate`, `max_arrivals` (these five are ignored when a source is given) |
| `gpu_heavy_prob` | 0.5 | Probability that a random job is GPU-heavy (synthetic jobs only) |
| `runtime_distribution` | `"uniform"` | `"uniform"` or `"lognormal"` (many short jobs, a few long ones; clipped to `[min_job_time, max_job_time]`) |
| `runtime_sigma` | 0.8 | Spread of the lognormal distribution (larger = heavier tail) |
| `render_mode` | `None` | If `"human"`, `render()` prints the state |

Machine order is fixed: all CPUs first, then all GPUs, stored in `machine_types`.

Then the env defines:

- **`observation_space`**: a Gymnasium `spaces.Dict`
- **`action_space`**: `spaces.Discrete(61)` by default

This is the conceptual core: what the agent sees and what it can do.

### 3.3 `observation_space` in detail

```text
{
  machine_busy:               MultiBinary(n_machines)     # 0 idle, 1 busy
  machine_time_to_completion: Box(0, max_exec_time)       # remaining time
  job_exec_time:              Box(..., shape=(10,))       # first 10 runtimes
  job_type:                   MultiDiscrete([3]*10)       # 0/1/2
  job_wait_time:              Box(0, max_wait_time)       # first 10 wait times
  queue_length:               Box(0, max_queue_length, (1,))  # TRUE queue size
}
```

Slots beyond the current queue length are zeros / `JOB_TYPE_EMPTY`.

### 3.4 `decode_action`

Maps the integer from the agent to `(job_index, machine_index)`.

- If the action is `wait_action` or out of range → `(None, None)` (wait).

### 3.5 `reset`

Called at the start of every episode:

1. `super().reset(seed=seed)` so randomness is reproducible (`self.np_random`)
2. `_reset_internal_state()`: time 0, empty queue, all machines idle
3. Sample `n_initial_jobs` random jobs via `_sample_job`
4. Sync the observation arrays with internal state
5. Return `(observation, info)`

You can override the queue size:

```python
obs, info = env.reset(seed=0, options={"n_jobs": 20})
```

### 3.6 `step` — the core of the simulator

Order of operations matches the MDP:

1. **Action handling**
   - `WAIT`: no assignment
   - Invalid: missing job or busy machine → `invalid_action=True`, no assignment, `INVALID_ACTION_PENALTY` added to the reward
   - Valid: pop the job from `job_queue`, mark the machine busy, set remaining time to `exec_time`
   - GPU-heavy on CPU → `misallocated=True`
2. **Time progression**: `sim_time += 1`
3. **State update**
   - Decrement remaining time on busy machines
   - Machines that hit 0 become idle and count toward `finished`
   - Increment `wait_time` for queued jobs
4. **Reward** using the equation above
5. **Termination / truncation**
6. **Return**: `obs, reward, terminated, truncated, info`

If a job with runtime 1 is assigned, time then advances by 1 immediately, so that job **finishes in the same step**. That is intended in this discrete-time model.

### 3.7 Helper methods

| Method | Role |
|--------|------|
| `_reset_internal_state` | Zero counters, arrays, and the queue |
| `_new_job` | Turn a job spec from the job source into a queue record (id, arrival time, ...) |
| `_sync_obs_from_state` | Copy the first 10 jobs and machine times into observation arrays |
| `_get_obs` | Return a copy so the agent cannot mutate internal state |
| `_get_info` | Diagnostics: time, queue length, completed count, `action_mask` |
| `action_masks` | Boolean mask of valid actions (job exists and machine idle; WAIT always valid) |
| `_add_arrivals` | Add the jobs the job source says arrive now (Poisson arrivals or trace jobs) |
| `_runtime` | Actual runtime = `ceil(exec_time * factor)`, at least 1 |
| `job_records` | Copies of all per-job records (for evaluation only) |
| `total_arrived_jobs` | Property: number of jobs that entered the system so far (= `len(job_records())`) |
| `render` | Print a snapshot when `render_mode="human"` |

Each queued job is a dict:

```python
{"id": int, "exec_time": float, "job_type": int, "wait_time": float,
 "arrival_time": int, "start_time": int | None, "finish_time": int | None,
 "machine": int | None, "run_time": float | None}
```

`exec_time` is the nominal runtime the agent sees; `run_time` is the actual runtime on the chosen machine (they differ only when `runtime_factors` is set). `start_time`, `finish_time`, `machine` and `run_time` stay `None` until the job reaches that stage.

### 3.8 `if __name__ == "__main__"`

A smoke test with no trained agent: sample random actions until the episode ends, then print total reward and completed jobs.

---

## 4. Small numerical example

Suppose two machines: CPU 0 and GPU 1, and two queued jobs:

| Job | Type | Runtime |
|-----|------|---------|
| 0 | GPU-heavy | 3 |
| 1 | CPU-heavy | 2 |

- Action `job=0, machine=0` (GPU-heavy on CPU) assigns the job and applies \(-5\), then time advances.
- After assignment one job remains in the queue → wait penalty \(-1\).
- Machine 0 remaining time becomes \(3-1=2\) (not finished) → no completion reward.
- Reward for that step: \(-5 + -1 = -6\).

Putting job 0 on the GPU (machine 1) would skip the misallocation penalty.

---

## 5. How to run it

From the project root (after installing dependencies):

```bash
pip install -r requirements.txt
python sim_env/cluster_env.py
```

Or from Python:

```python
from sim_env.cluster_env import ClusterEnv

env = ClusterEnv()
obs, info = env.reset(seed=42)

terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()  # later: the trained agent
    obs, reward, terminated, truncated, info = env.step(action)

print(info["jobs_completed"], info["sim_time"])
```

### Scenario presets

```python
from sim_env.scenarios import make_env, split_seeds

env = make_env("realistic")                 # a named configuration
env = make_env("online", n_gpus=4)          # preset + single overrides
train_seeds, test_seeds = split_seeds(n_train=100, n_test=20)   # disjoint seed lists
```

Train the agent only on `train_seeds` and report results on `test_seeds`. `python run_baselines.py --list-scenarios` prints the descriptions.

### Replaying a job trace

Jobs can come from a CSV file with the columns `arrival_time`, `runtime` and `job_type` (`cpu`/`gpu`):

```python
from sim_env.cluster_env import ClusterEnv
from sim_env.job_sources import TraceJobSource
from utils.trace_loader import load_trace_csv

trace = load_trace_csv("data/my_trace.csv", time_unit=60)   # seconds -> 1-minute steps
env = ClusterEnv(job_source=TraceJobSource(trace), max_exec_time=500)
```

Jobs with `arrival_time <= 0` form the initial queue; the others join the queue when the simulation reaches their arrival time. Replay is deterministic (the seed is not used). `reset(options={"n_jobs": n})` uses only the first `n` jobs of the trace. If a trace has long jobs, raise `max_exec_time` (the env refuses a runtime above it). A small example is in `tests/data/sample_trace.csv`.

The env is also registered with Gymnasium once `sim_env.cluster_env` is imported, so it can be created with `gym.make("ClusterScheduler-v0", n_cpus=2)`. It passes `gymnasium.utils.env_checker.check_env`.

Useful `info` fields:

- `assigned`, `invalid_action`, `misallocated`, `wasted_gpu`
- `action_mask` (bool array over all actions, also from `env.action_masks()`)
- `jobs_finished_this_step`
- `queue_length`, `jobs_completed`, `sim_time`
- `total_arrived_jobs`: jobs that entered the system so far (initial queue + later arrivals), also `env.total_arrived_jobs`

---

## 6. Next steps

`utils/wrappers.py` provides `NormalizeObs`, a wrapper that scales every observation to [0, 1] for neural networks. The simulator is ready. Upcoming project work:

1. Baseline heuristics in `agents/`: FIFO, SJF, type-aware Greedy, and EASY Backfilling (done; run `python run_baselines.py`)
2. An RL agent (e.g. DQN) trained on `ClusterEnv`
3. Compare reward, waiting time, and misallocation count
4. Later: feed the queue from real traces in `data/` instead of random jobs

---

## 7. Current limitations

- Jobs are sampled randomly by default; real logs can be replayed with `TraceJobSource`, but no real college-cluster logs are in the repo yet
- By default no new jobs arrive during an episode (the queue is fixed at `reset`); set `arrival_rate` and `max_arrivals` to enable arrivals
- The heterogeneity penalty is one-directional by default (GPU-heavy on CPU); set `wasted_gpu_penalty` to also penalize CPU-heavy on GPU
- The agent sees only the first 10 jobs, but `queue_length` in the observation tells it the true queue size
- EASY Backfilling compares a candidate's nominal runtime with the reservation time, which is exact in every preset but approximate if a job's *preferred* machine type is given a factor other than 1.0 (see the `EASYBackfillPolicy` docstring)
- Every job needs exactly one machine, so EASY Backfilling's reservation never blocks anything and EASY behaves exactly like a type-aware FIFO (see the `EASYBackfillPolicy` docstring); its backfilling only becomes meaningful once multi-machine jobs are modeled
- By default runtime is the same on every machine; set `runtime_factors` so a bad placement is physically slower, not only a reward penalty
- An invalid action still costs a lost step (plus the \(-2\) penalty); use `action_masks()` to avoid them
