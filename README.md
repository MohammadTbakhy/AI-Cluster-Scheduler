# AI System for Parallel Scheduling in a Heterogeneous Environment 🚀


## 📖 Project Overview
Modern computing systems run a massive number of jobs concurrently on heterogeneous processors (CPUs, GPUs, TPUs). Scheduling these jobs efficiently is a complex challenge because execution times vary drastically, and new jobs arrive continuously. This graduation project aims to build an AI-driven simulator and utilize **Reinforcement Learning (RL)** and **Deep Learning** to learn and discover superior scheduling strategies.

## 🎯 Objectives
1. **Cluster Simulation:** Build a faithful, custom Python simulator using real-world data from our college's cluster.
2. **RL Agent Development:** Train an AI agent using Deep Reinforcement Learning (e.g., Deep Q-Learning, PUCT) to make optimal scheduling decisions (Which job? When? On which processor?).
3. **Benchmarking:** Compare the AI agent's performance against traditional heuristics (FIFO, SJF, etc.).
4. **Strategy Extraction:** Analyze the trained model to extract simple, understandable principles.

## 📂 Project Structure
* 📁 `data/`: Real cluster logs and dataset files.
* 📁 `sim_env/`: The custom simulator code (Environment) modeling the cluster. See [`sim_env/README.md`](sim_env/README.md) for a detailed explanation of the MDP algorithm and `cluster_env.py`.
* 📁 `agents/`: The AI models (RL agents) and traditional heuristic baseline algorithms. `base_policy.py` defines the shared `select_action(obs)` interface; `baselines.py` implements FIFO, SJF, type-aware Greedy, and EASY Backfilling.
* 📁 `dashboard/`: Interactive web-based dashboard and visualization suite (`app.py`, `simulator.py`, `components.py`).
* 📁 `notebooks/`: Jupyter Notebooks for data analysis and prototyping.
* 📁 `utils/`: Helper functions, data parsers, and evaluation metrics (`evaluation.py`: run an episode and collect metrics).
* 📁 `tests/`: `pytest` tests for the policies and metrics.
* 📄 `run_baselines.py`: Benchmarks the baselines on the same seeds.
* 📄 `run_dashboard.py`: Convenience CLI launcher script for the interactive dashboard.
* 📄 `requirements.txt`: Required Python packages.

## ▶️ Running
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Simulator & Baselines
python sim_env/cluster_env.py               # simulator smoke test (random actions)
python run_baselines.py                     # benchmark FIFO / SJF / Greedy / EASY on seeds 0..9
python run_baselines.py --seeds 0 --verbose # trace every scheduling decision
python -m pytest                            # run the tests

# 3. Interactive Web Dashboard
streamlit run dashboard/app.py              # launch the dashboard in your browser
# OR
python run_dashboard.py
```
`run_baselines.py` reports, per policy: total reward, makespan (`sim_time` at the end), average waiting time (time from reset until a job starts), and number of misallocations (GPU-heavy job on a CPU).

## 🖥️ Interactive Web Dashboard & Visualization Suite
The project includes a web dashboard built with **Streamlit & Plotly** to visually simulate, inspect, and benchmark scheduling policies in real time:

* **Cluster Hardware Telemetry (4 CPUs + 2 GPUs):** Live cards for each processor displaying occupancy (`BUSY` vs. `IDLE`), remaining time-to-completion (`TTC`), active job ID, and dynamic progress bars. Misallocations are highlighted in prominent red warnings.
* **Active Job Queue & Gantt Timeline:** Real-time visual cards for queued jobs showing type affinity (`CPU-heavy` vs. `GPU-heavy`), execution estimates, and cumulative wait times. An interactive discrete-time Gantt chart visualizes job placements across processors with an animated current-time cursor.
* **Playback Engine:** Scrub through any time step ($t=0 \dots T_{\max}$), play/pause animations with variable speed, or step tick-by-tick to observe scheduling decisions.
* **Head-to-Head Tournament Mode:** Benchmark EASY Backfilling, Type-Aware Greedy, SJF, FIFO, and Random policies on identical seeds side-by-side with comparative metric tables and multi-panel charts.
* **Zero MDP Modifications:** The dashboard hooks into `ClusterEnv.step()` and `BasePolicy.select_action(obs)` purely from external telemetry, preserving mathematical formulation and reward structures intact.

## 👥 Team & Supervision
* **Supervisors:** Dr. Zur Luria & Dr. Efraim
* **Developers:** Mohammad Tbakhy & Omar Aqel
