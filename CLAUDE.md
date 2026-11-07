# CLAUDE.md

Guidance for Claude Code when working in this repository.

## 1. Project overview

Graduation project (supervisors: Dr. Zur Luria & Dr. Efraim): an AI system for parallel
job scheduling on a heterogeneous cluster (CPUs + GPUs). We build a Python simulator as a
Gymnasium environment, implement traditional baseline policies, train a Deep RL agent, and
benchmark it against the baselines. Later the simulator will use real logs from the
college cluster.

Two overarching goals:

1. **Performance**: schedule jobs as efficiently as possible (low waiting time, good
   resource utilization).
2. **Understanding**: identify the strategies the trained agent learns and extract
   simple, explainable scheduling principles from them.

Concrete objectives (as listed in `README.md`):

1. **Cluster Simulation**: a faithful Python simulator using real data from the college cluster.
2. **RL Agent Development**: a Deep RL agent (e.g. Deep Q-Learning, PUCT) that decides
   which job to run, when, and on which processor.
3. **Benchmarking**: compare the agent against traditional heuristics (FIFO, SJF, etc.).
4. **Strategy Extraction**: analyze the trained model to extract simple, understandable principles.

`README.md` (maintained by the teammate) is the source of truth for the project's goals
and structure. If this file disagrees with it, follow `README.md` and point out the conflict.

## 2. Repository structure

| Path               | Purpose                                                        | Status                                                                                                              |
| ------------------ | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `sim_env/`         | Cluster simulator                                              | `cluster_env.py` (Gymnasium env), `mdp_design.md` (short MDP spec), `README.md` (detailed algorithm and code guide) |
| `agents/`          | Baseline heuristics and RL agents                              | `base_policy.py` (`BasePolicy`, `select_action(obs)`), `baselines.py` (FIFO, SJF, Greedy, EASY)                     |
| `data/`            | Real cluster logs and datasets                                 | Empty (`.gitkeep` only)                                                                                             |
| `notebooks/`       | Jupyter notebooks for analysis and prototyping                 | Empty (`.gitkeep` only)                                                                                             |
| `utils/`           | Helpers, data parsers, evaluation metrics                      | `evaluation.py` (`run_episode` -> metrics dict)                                                                     |
| `tests/`           | `pytest` tests                                                 | Policies and metrics                                                                                                |
| `run_baselines.py` | Benchmark runner for the baselines                             |                                                                                                                     |
| `requirements.txt` | Python dependencies (`gymnasium`, `numpy`, `pytest`, unpinned) |                                                                                                                     |
| `README.md`        | Project-level overview                                         |                                                                                                                     |

## 3. Current state of the simulator

`sim_env/cluster_env.py` defines `ClusterEnv(gym.Env)`, a discrete-time simulator
(one `step` = one time unit). Defaults: 4 CPUs + 2 GPUs (CPUs first, then GPUs),
10 initial jobs with random type and integer runtime in [1, 10], `max_episode_steps=1000`.

- **State** (`spaces.Dict`): per machine `machine_busy` and `machine_time_to_completion`;
  for the first `MAX_QUEUE_OBSERVE = 10` queued jobs `job_exec_time`, `job_type`
  (0 empty, 1 CPU-heavy, 2 GPU-heavy) and `job_wait_time`, zero-padded.
- **Action** (`spaces.Discrete`): `action = job_index * n_machines + machine_index`;
  the last index is WAIT (`10 * n_machines`, so 61 actions by default). Invalid actions
  (missing job or busy machine) are a no-op and time still advances. No action masking yet.
- **Reward** per step: `WAIT_PENALTY` (-1) x jobs still in the queue
  - `COMPLETION_REWARD` (+10) x jobs finished this step
  - `MISALLOCATION_PENALTY` (-5) if a GPU-heavy job was placed on a CPU.
- **Episode end**: `terminated` when the queue is empty and all machines are idle;
  `truncated` when `max_episode_steps` is reached.
- `info` keys: `assigned`, `invalid_action`, `misallocated`, `jobs_finished_this_step`,
  `allocated_job_type`, `queue_length`, `jobs_completed`, `sim_time`.

Known limitations (from `sim_env/README.md`):

- Jobs are sampled randomly; no real cluster logs yet.
- No new jobs arrive during an episode (the queue is fixed at `reset`).
- The heterogeneity penalty is one-directional (GPU-heavy on CPU only).
- The agent sees only the first 10 jobs even if the queue is longer.
- Runtime is the same on CPU and GPU (no processor-dependent slowdown).

## 4. Commands

Run from the repository root:

```bash
pip install -r requirements.txt   # install dependencies
python sim_env/cluster_env.py     # smoke test: one episode with random actions
python run_baselines.py           # benchmark baselines (--seeds, --per-seed, --verbose)
python -m pytest                  # run tests (config in pytest.ini)
```

- Policies get static config (`n_machines`, `machine_types`, `wait_action`) from the env
  at construction, but decide from `obs` only.
- Lint/format: TODO. No linter or formatter is configured yet.

## 5. Working rules

- The user is a student who must be able to explain every line to the supervisors.
  Explain the plan and design decisions in simple terms **before** writing code, and
  wait for approval.
- Make small, focused changes. Touch only what the task requires.
- Editing existing files (including `README.md` and `sim_env/README.md`) is allowed, but
  always ask first: say which file, what changes, and why.
- Do **not** change the reward function, constants, or MDP design in
  `sim_env/cluster_env.py` without asking first.
- Write `pytest` tests for new logic.
- Code, comments, docstrings and documentation are in English.
- Keep results reproducible: explicit seeds, and configurable parameters instead of
  hard-coded numbers.
- - Git workflow: Automatically create a local Git commit (`git add` and `git commit`) on your own after every meaningful logical unit of work (e.g., implementing a new function, adding a new file, modifying a specific component, or fixing a bug). Do not wait for my explicit request to commit.
- Commit Messages: Write highly descriptive commit messages explaining exactly _what_ changes were made and _why_. This is essential for me to track your modifications and understand the logic behind each step.
- **CRUCIAL:** NEVER execute `git push`. You are only allowed to make local commits. I will review the commit history and handle pushing to GitHub myself at the end.
  - Explain concepts, algorithms logic, and Git commands to me in Arabic, but keep all code, variables, docstrings, and commit messages strictly in English.
  - When implementing new baseline algorithms, include clear print statements or basic logging so I can trace the scheduling decisions step-by-step in the terminal.

## 6. Documentation rule

After any change that adds files, folders or run commands, or changes how something is
used, propose the matching update to `README.md` and/or `sim_env/README.md` in the same
change, and state exactly which lines changed. Do not touch READMEs for tiny internal
changes.

## 7. Roadmap

1. Richer simulator: per-job records and metrics, processor-dependent runtimes,
   continuous job arrivals, action masking, normalization.
2. Baselines (FIFO, SJF, Greedy, and EASY Backfilling done) and an evaluation framework.
3. Real data analysis (college cluster logs).
4. RL agent (e.g. Deep Q-Learning, PUCT, as in `README.md`).
5. Experiments: benchmark the agent against the baselines.
6. Strategy extraction: derive simple principles from the trained agent.
7. Final report.
