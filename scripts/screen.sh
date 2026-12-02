#!/bin/bash
#SBATCH --job-name=ef_screen
#SBATCH --account=cse598s004w26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%j.out
# Quick screen of workload variants (see scripts/screen.py). Activate the environment first:
#   sbatch scripts/screen.sh                      every variant in scripts/screen_plan.json
#   sbatch scripts/screen.sh --only vit5 clip5    chosen variants
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load gcc/13.2.0 2>/dev/null || true
export CC=$(which gcc) CXX=$(which g++) PYTHONUNBUFFERED=1 PYTHONPATH=src:.
nvidia-smi --query-gpu=name,power.limit --format=csv
python scripts/screen.py scripts/screen_plan.json "$@"
