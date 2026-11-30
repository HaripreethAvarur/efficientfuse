#!/bin/bash -l
#SBATCH --job-name=greenfuse
#SBATCH --account=cse598s004w26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
# Run GreenFuse on a whole GPU. Activate your Python environment first; the job inherits it.
#   sbatch run.sh w4                     one workload, its default shapes
#   sbatch run.sh w4 --shapes 4096x4096  chosen shapes
#   sbatch run.sh all                    every workload (several hours)
#   bash run.sh w4                       same, on a GPU node you already hold
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module load gcc/13.2.0 2>/dev/null || true   # TorchInductor needs gcc >= 9 (Great Lakes default is 8.5)
export CC=$(which gcc) CXX=$(which g++) PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,uuid,power.limit --format=csv
python main.py "$@"
