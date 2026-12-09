#!/bin/bash
#SBATCH --job-name=nic-nested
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
# Nested selection of the boundary classifier on the final feature set (base groups + zero-shot judge):
# one task per CV seed (0 to 4).
# Usage, from your code copy on Jed: sbatch slurm/nested_selection.sbatch
set -euo pipefail
D=/work/cs-433/nicollier_433
W=$D/users/$USER
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
# Import the package from this code copy, not from the editable install of $D/code.
export PYTHONPATH=$W/code/src
cd $W/code
python scripts/nested_selection.py --labels $D/data/Indexation_selection.csv --meta $D/outputs/video_meta.csv \
    --out $W/out --extra judge --seed "$SLURM_ARRAY_TASK_ID"
