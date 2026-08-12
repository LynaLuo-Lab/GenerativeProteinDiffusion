#!/bin/bash

# --- SLURM DIRECTIVES ---
#SBATCH --job-name=piezo_baselines
#SBATCH --array=0-5
#SBATCH --output=baselines/slurm/logs/baseline_%A_%a.log
#SBATCH --error=baselines/slurm/logs/baseline_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=defq

# Submit from the project root (same convention as slurm/submit_job.slurm):
#   cd ~/PycharmProjects/NewBrownian
#   mkdir baselines/slurm/logs                 # one time
#   python baselines/prepare_data.py           # one time
#   sbatch baselines/slurm/train_array.slurm

# --- ENVIRONMENT SETUP ---
echo "Starting job on $(hostname)"
echo "Date: $(date)"
nvidia-smi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate NewBrownian

export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# ==========================================================================
#  CONFIG — array task -> (model, seed)
# ==========================================================================
TASKS=(
    "score_dynamics 0"
    "score_dynamics 1"
    "score_dynamics 2"
    "graphormer3d 0"
    "graphormer3d 1"
    "graphormer3d 2"
)

read -r MODEL SEED <<<"${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task=$SLURM_ARRAY_TASK_ID  model=$MODEL  seed=$SEED"

# ==========================================================================
#  TRAIN + EVAL  (paths relative to project root, like slurm/submit_job.slurm)
# ==========================================================================
cd "baselines/$MODEL"

srun python train.py \
    --seed "$SEED" \
    --out-dir "outputs/seed${SEED}" \
    --log-name "${MODEL}_seed${SEED}" \
    --max-epochs 500

srun python eval.py \
    --ckpt "outputs/seed${SEED}/best.ckpt" \
    --out-dir "outputs/seed${SEED}"

echo "Job finished at $(date)"
