#!/bin/bash
#SBATCH -J var_train
#SBATCH --partition=defq
#SBATCH --output=logs/var.%j.out
#SBATCH --error=logs/var.%j.err
#SBATCH --get-user-env
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=240:00:00

# Train, roll out and animate one model end to end. The module/conda lines
# below are site specific; edit them for your cluster.
module load anaconda3
source /shared/apps/anaconda3/2024.02/etc/profile.d/conda.sh
conda activate cuda_env

MODEL="${MODEL:-var}"

mkdir -p logs outputs checkpoints

START_TIME=$(date +%s)

echo "start train ($MODEL)"
python train.py --model-type "$MODEL" > "logs/train_${MODEL}.out"
echo done train

echo "start eval ($MODEL)"
python eval.py --model-type "$MODEL" > "logs/eval_${MODEL}.out"
echo done eval

echo "start analyze ($MODEL)"
python analyze.py --npz outputs/rollout_pred_gt.npz > "logs/analyze_${MODEL}.out"
echo done analyze

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "Total job runtime: $((ELAPSED/3600))h $(((ELAPSED%3600)/60))m $((ELAPSED%60))s"
