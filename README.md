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
* 📁 `agents/`: The AI models (RL agents) and traditional heuristic baseline algorithms.
* 📁 `notebooks/`: Jupyter Notebooks for data analysis and prototyping.
* 📁 `utils/`: Helper functions, data parsers, and evaluation metrics.
* 📄 `requirements.txt`: Required Python packages.

## 👥 Team & Supervision
* **Supervisors:** Dr. Zur Luria & Dr. Efraim
* **Developers:** Mohammad Tbakhy & Omar Aqel
