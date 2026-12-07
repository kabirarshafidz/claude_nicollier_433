#!/bin/bash
#SBATCH --job-name=nic-ablation
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=/work/cs-433/nicollier_433/users/%u/logs/%x-%A_%a.out
# Leave-one-out ablation of the final boundary model (GB-bag on the base groups + zero-shot judge):
# one task per CV seed (0 to 4); each task refits the model without each feature group in turn.
# Usage, from your code copy on Jed: sbatch slurm/ablation.sbatch
set -euo pipefail
D=/work/cs-433/nicollier_433
W=$D/users/$USER
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
# Import the package from this code copy, not from the editable install of $D/code.
export PYTHONPATH=$W/code/src
cd $W/code
python scripts/compare_feature_sets.py --labels $D/data/Indexation_selection.csv --meta $D/outputs/video_meta.csv \
    --out $W/out --mode drop --kind GB-bag --extra judge --seed "$SLURM_ARRAY_TASK_ID"
