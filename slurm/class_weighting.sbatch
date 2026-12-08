#!/bin/bash
#SBATCH --job-name=nic-classw
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-9
#SBATCH --output=/work/cs-433/nicollier_433/users/%u/logs/%x-%A_%a.out
# Class-weighted boundary classifiers on the final feature set (base groups + zero-shot judge):
# 2 classifiers x 5 CV seeds = 10 tasks; task i runs KINDS[i / 5] with seed i % 5.
# Usage, from your code copy on Jed: sbatch slurm/class_weighting.sbatch
set -euo pipefail
D=/work/cs-433/nicollier_433
W=$D/users/$USER
KINDS=(LR-bal GB-bag-bal)
KIND=${KINDS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=$((SLURM_ARRAY_TASK_ID % 5))
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
# Import the package from this code copy, not from the editable install of $D/code.
export PYTHONPATH=$W/code/src
cd $W/code
python scripts/compare_feature_sets.py --labels $D/data/Indexation_selection.csv --meta $D/outputs/video_meta.csv \
    --out $W/out --mode base --kind "$KIND" --extra judge --seed "$SEED"
