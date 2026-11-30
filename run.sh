#!/bin/bash
#SBATCH --job-name=efficientfuse
#SBATCH --account=cse598s004w26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out
# Measure specific workloads (list: docs/WORKLOADS.md) on one whole GPU.
# Activate your Python environment first; the job inherits it.
#   sbatch run.sh bert_layer             one workload, its default cases
#   sbatch run.sh bert_layer --cases b8_s128   chosen cases
#   sbatch run.sh bert_layer gpt2_mlp    several specific workloads, one after another
#   bash run.sh bert_layer               same, on a GPU node you already hold
# Each run writes results/<workload>/<case>/ and refreshes results/README.md.
# Not a login shell (#!/bin/bash -l) on purpose: that would replace the activated Python.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module load gcc/13.2.0 2>/dev/null || true # TorchInductor needs gcc >= 9 (Great Lakes default: 8.5)
export CC=$(which gcc) CXX=$(which g++) PYTHONUNBUFFERED=1

if ! python -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" 2>/dev/null; then
    echo "run.sh: $(which python) has no CUDA build of PyTorch." >&2
    echo "Activate the efficientfuse environment (e.g. conda activate env_scalable), then resubmit." >&2
    exit 1
fi
echo "python: $(which python)"
nvidia-smi --query-gpu=name,uuid,power.limit --format=csv
python main.py run "$@"
