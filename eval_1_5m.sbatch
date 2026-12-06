#!/bin/bash
#SBATCH --partition=main
#SBATCH --job-name=eval_1_5m
#SBATCH --output=eval-%J.out
#SBATCH --time=0-01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/mohammadtb/AI-Cluster-Scheduler
module load anaconda
source activate scheduler_env

mkdir -p results

echo "Running evaluation on host: $(hostname)"

python -u run_baselines.py \
  --scenario realistic \
  --seeds $(seq 1000000 1000019) \
  --with-random \
  --ci \
  --rl-model models/maskable_ppo_1_5m.zip \
  --out results/benchmark_1_5m.csv

python -u run_baselines.py \
  --scenario realistic \
  --seeds $(seq 1000000 1000019) \
  --with-random \
  --ci \
  --rl-model models/maskable_ppo_1_5m.zip \
  --out results/benchmark_1_5m.json
