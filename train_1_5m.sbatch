#!/bin/bash
#SBATCH --partition=main
#SBATCH --job-name=ppo_1_5m
#SBATCH --output=job-%J.out
#SBATCH --time=0-08:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

set -euo pipefail

cd /home/mohammadtb/AI-Cluster-Scheduler
module load anaconda
source activate scheduler_env

echo "Running on host: $(hostname)"
nvidia-smi -L || true

python -u train_rl.py \
  --scenario realistic \
  --timesteps 1500000 \
  --n-train-seeds 10000 \
  --n-steps 4096 \
  --batch-size 256 \
  --ent-coef 0.002 \
  --lr 3e-4 \
  --gamma 0.995 \
  --net-arch 128,128 \
  --eval-freq 50000 \
  --save-path models/maskable_ppo_1_5m.zip
