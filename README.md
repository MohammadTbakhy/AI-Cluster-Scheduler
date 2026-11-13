# AI System for Parallel Scheduling in a Heterogeneous Environment 🚀


## 📖 Project Overview
Modern computing systems run a massive number of jobs concurrently on heterogeneous processors (CPUs, GPUs, TPUs). Scheduling these jobs efficiently is a complex challenge because execution times vary drastically, and new jobs arrive continuously. This graduation project aims to build an AI-driven simulator and utilize **Reinforcement Learning (RL)** and **Deep Learning** to learn and discover superior scheduling strategies.

## 🎯 Objectives
1. **Cluster Simulation:** Build a faithful, custom Python simulator using real-world data from our college's cluster.
2. **RL Agent Development:** Train an AI agent using Deep Reinforcement Learning (e.g., Deep Q-Learning, PUCT) to make optimal scheduling decisions (Which job? When? On which processor?).
3. **Benchmarking:** Compare the AI agent's performance against traditional heuristics (FIFO, SJF, etc.).
4. **Strategy Extraction:** Analyze the trained model to extract simple, understandable principles.

## 🧠 MDP Formulation (summary)
The simulator (`sim_env/cluster_env.py`) is a Gymnasium environment; one `step` is one time unit.
* **State:** for every machine, busy/idle and remaining time; for the first 10 queued jobs, estimated runtime, type (CPU-heavy / GPU-heavy) and waiting time; plus the true queue length.
* **Action:** assign one visible job to one machine (`job_index * n_machines + machine_index`) or WAIT. `env.action_masks()` marks the valid actions (ready for `MaskablePPO`).
* **Reward:** -1 per waiting job per step, +10 per finished job, -5 for a GPU-heavy job on a CPU, -2 for an invalid action.

Full details (dynamics, runtime slowdown factors, job arrivals, scenarios): [`sim_env/README.md`](sim_env/README.md).

## 📊 Dashboard
![Streamlit dashboard: live cluster state, KPIs and machine cards](docs/images/dashboard.png)

`python run_dashboard.py` runs any baseline step by step on a chosen scenario and compares all policies in a benchmark tab.

## 📂 Project Structure
* 📁 `data/`: Real cluster logs and dataset files.
* 📁 `sim_env/`: The custom simulator code (Environment) modeling the cluster. See [`sim_env/README.md`](sim_env/README.md) for a detailed explanation of the MDP algorithm and `cluster_env.py`.
* 📁 `agents/`: The AI models (RL agents) and traditional heuristic baseline algorithms. `base_policy.py` defines the shared `select_action(obs)` interface; `baselines.py` implements FIFO, SJF, type-aware Greedy, SmartGreedy (Greedy that moves a GPU-heavy job to an idle CPU when that finishes it sooner despite the CPU slowdown), EASY Backfilling and a `RandomValidPolicy` (random among valid actions, the lower bound an agent must beat).
* 📁 `dashboard/`: Interactive Streamlit dashboard for real-time cluster visualization, Gantt timelines, and baseline benchmarking.
* 📁 `notebooks/`: Jupyter Notebooks for data analysis and prototyping.
* 📁 `utils/`: Helper functions, data parsers, and evaluation metrics (`evaluation.py`: run an episode, `evaluate_policy` over many seeds with mean / std / 95% CI, and CSV/JSON export; `wrappers.py`: `NormalizeObs` observation wrapper; `trace_loader.py`: read a CSV job trace).
* 📁 `tests/`: `pytest` tests for the policies and metrics.
* 📁 `docs/images/`: Images used in this README.
* 📄 `run_baselines.py`: Benchmarks the baselines on the same seeds.
* 📄 `requirements.txt`: Required Python packages.

## ▶️ Running
```bash
pip install -r requirements.txt
python sim_env/cluster_env.py               # simulator smoke test (random actions)
python run_baselines.py                     # benchmark FIFO / SJF / Greedy / SmartGreedy / EASY on seeds 0..9
python run_baselines.py --seeds 0 --verbose # trace every scheduling decision
python run_baselines.py --list-scenarios    # named presets: default, high_load, online, realistic, ...
python run_baselines.py --scenario realistic # benchmark on a preset (flags such as --n-gpus override it)
python run_baselines.py --with-random --ci --out results.csv  # add the random lower bound, show 95% CIs, save results (.csv or .json)
python run_baselines.py --arrival-rate 0.7 --max-arrivals 20 --n-jobs 5   # jobs arrive during the episode
python run_baselines.py --gpu-heavy-on-cpu-factor 3                      # GPU-heavy job is 3x slower on a CPU
python -m pytest                            # run the tests
python run_dashboard.py                     # launch the interactive Streamlit dashboard (or: streamlit run dashboard/app.py)
```
`run_baselines.py` reports, per policy: total reward, makespan (`sim_time` at the end), average waiting time (time from reset until a job starts), average slowdown (turnaround / runtime; 1.0 = never waited), CPU and GPU utilization (share of the makespan the CPUs / GPUs were running a job), and number of misallocations (GPU-heavy job on a CPU).

## 🗺️ Project Status / Roadmap
- [x] Gymnasium simulator: heterogeneous CPUs/GPUs, runtime slowdown factors, online arrivals, trace replay, action masking, named scenarios
- [x] Baselines: FIFO, SJF, type-aware Greedy, SmartGreedy, EASY Backfilling, random lower bound
- [x] Evaluation framework: waiting time, slowdown, CPU/GPU utilization, 95% CIs, CSV/JSON export, Streamlit dashboard
- [ ] **Next milestone (in development):** `agents/rl_agent.py`, an RL agent (DQN / MaskablePPO) trained on `ClusterEnv`
- [ ] Real college-cluster logs in `data/`
- [ ] Benchmark the agent against the baselines and extract simple scheduling principles

## 👥 Team & Supervision
* **Supervisors:** Dr. Zur Luria & Dr. Efraim
* **Developers:** Mohammad Tbakhy & Omar Aqel
