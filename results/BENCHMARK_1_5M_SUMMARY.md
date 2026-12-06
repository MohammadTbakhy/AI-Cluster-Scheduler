# 1.5M-Step MaskablePPO Benchmark Summary (`realistic` Scenario)

**Training Job:** SLURM Job `76896` (`ppo_1_5m` on GPU node `l40s`)  
**Evaluation Job:** SLURM Job `76897` (`eval_1_5m` on `HPC-GTX1080ti-04`)  
**Best Checkpoint:** `models/maskable_ppo_1_5m.zip` (also copied to `models/maskable_ppo_scheduler.zip`)  
**Training Configuration:**
- Scenario: `realistic` (4 CPUs + 2 GPUs, online arrivals, heavy-tailed runtimes `1–40`, 60% GPU-heavy, 3x CPU slowdown)
- Timesteps: `1,500,000` (`PairwiseSchedulerExtractor`, `VecNormalize(norm_obs=False, norm_reward=True, clip_reward=10.0)`)
- Hyperparameters: `--n-train-seeds 10000` (`0..9979` fit, `9980..9999` val), `--n-steps 4096`, `--batch-size 256`, `--ent-coef 0.002`, `--lr 3e-4` (linear decay to `5e-5`), `--gamma 0.995`, `--net-arch 128,128`, `--eval-freq 50000`

---

## 1. Validation Learning Curve Progression (`val_seeds` `9980..9999`)

| Training Steps | Validation Reward | Makespan | Avg Wait | Misallocations | Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `50,000` | `-175.9` | `123.2` | `13.55` | `10.3` | Saved |
| `100,000` | `-112.9` | `116.7` | `11.84` | `9.7` | Saved |
| `250,000` | `-24.8` | `105.5` | `9.74` | `6.8` | Saved |
| `500,000` | `+21.1` | `106.7` | `8.65` | `5.2` | Saved |
| `750,000` | `+57.8` | `110.1` | `7.65` | `4.9` | Saved |
| `1,000,000` | `+80.8` | `115.0` | `7.10` | `4.1` | Saved |
| **`1,300,000`** | **`+98.9`** | `111.0` | **`6.67`** | **`3.5`** | **Best Checkpoint** |
| `1,500,000` | `+89.1` | `112.8` | `6.93` | `3.6` | Final Eval |

---

## 2. Held-Out Test Comparison (`test_seeds` `1000000..1000019`)

Evaluated via `run_baselines.py --scenario realistic --seeds $(seq 1000000 1000019) --with-random --ci --rl-model models/maskable_ppo_1_5m.zip`.  
Raw outputs exported to `results/benchmark_1_5m.csv` and `results/benchmark_1_5m.json`.

| Policy | Reward (±95% CI) | Makespan | Avg Wait | Slowdown | CPU Util | GPU Util | Misallocations | Invalid | Done |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MaskablePPO (1.5M)** | **`+114.6` (±41.7)** | `113.2` | **`6.11`** | `1.82` | `65%` | `64%` | `4.3` | `0` | `True` |
| **SmartGreedy** | `+78.2` (±35.3) | `105.2` | `7.71` | `1.67` | `31%` | `88%` | `0.4` | `0` | `True` |
| **Greedy** | `+67.1` (±37.8) | `106.2` | `8.08` | `1.72` | `27%` | `90%` | `0.0` | `0` | `True` |
| **SJF** | `+20.1` (±50.4) | `132.4` | `7.61` | `1.52` | `73%` | `53%` | `12.7` | `0` | `True` |
| **FIFO** | `-135.4` (±88.9) | `119.3` | `12.27` | `3.05` | `78%` | `59%` | `11.2` | `0` | `True` |
| **Random** | `-143.8` (±79.4) | `118.7` | `12.62` | `3.11` | `76%` | `62%` | `10.4` | `0` | `True` |
| **EASY** | `-175.4` (±92.2) | `100.8` | `15.01` | `4.17` | `29%` | `94%` | `0.0` | `0` | `True` |

### Key Takeaways
- **Surpassed `SmartGreedy` & `Greedy`:** `MaskablePPO` (`+114.6`) outperformed `SmartGreedy` (`+78.2`) by **`+36.4`** reward points and `Greedy` (`+67.1`) by **`+47.5`** reward points on unseen `test_seeds` (`1000000..1000019`).
- **Lowest Average Wait Time:** `6.11` steps vs. `7.71` (`SmartGreedy`) and `8.08` (`Greedy`).
- **Progress over 500k Baseline:** Improved from `+48.9` reward / `5.5` misallocations (500k checkpoint) to `+114.6` reward / `4.3` misallocations (1.5M best checkpoint).

---

## 3. Dashboard Simulator Verification (`dashboard/simulator.py`)

Verified `run_simulation(policy_name="RL Agent (MaskablePPO)", seed=1000000)` using `models/maskable_ppo_scheduler.zip` across both target scenarios (server launched on port `8505` for `run_dashboard.py` compatibility; programmatic simulation verified cleanly with 0 invalid actions):
- **`realistic`:** `reward = 250.0`, `makespan = 90`, `avg_wait = 2.29`, `misallocations = 4`, `invalid_actions = 0`
- **`gpu_bottleneck`:** `reward = -18.0`, `makespan = 29`, `avg_wait = 9.65`, `misallocations = 5`, `invalid_actions = 0`
