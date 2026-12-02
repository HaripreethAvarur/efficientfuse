#!/bin/bash
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out
# Shared work queue over several GPU jobs (and accounts). Each worker job claims the next
# unclaimed workload listed in runs/queue/order.txt (one name per line; mkdir is the atomic
# claim), runs `python main.py run <workload>`, and exits. Chain workers per account, e.g.:
#   mkdir -p runs/queue/claimed && printf "%s\n" vit_layer clip_vision_layer > runs/queue/order.txt
#   prev=$(sbatch --parsable --account=ACCOUNT --time=04:00:00 scripts/worker.sh)
#   prev=$(sbatch --parsable --account=ACCOUNT --time=04:00:00 \
#          --dependency=afterany:$prev scripts/worker.sh)        # ...repeat
# Spare workers find the queue empty and exit at once. Activate the environment first.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load gcc/13.2.0 2>/dev/null || true
export CC=$(which gcc) CXX=$(which g++) PYTHONUNBUFFERED=1
for w in $(cat runs/queue/order.txt); do
    if mkdir "runs/queue/claimed/$w" 2>/dev/null; then
        echo "$SLURM_JOB_ID $SLURM_JOB_ACCOUNT $(hostname) $(date '+%F %T')" > "runs/queue/claimed/$w/by"
        echo "worker $SLURM_JOB_ID ($SLURM_JOB_ACCOUNT) claimed $w"
        nvidia-smi --query-gpu=name,uuid,power.limit --format=csv
        python main.py run "$w"
        status=$?
        echo "$status $(date '+%F %T')" > "runs/queue/claimed/$w/done"
        exit $status
    fi
done
echo "worker $SLURM_JOB_ID ($SLURM_JOB_ACCOUNT): queue empty"
