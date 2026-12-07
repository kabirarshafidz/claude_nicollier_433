#!/bin/bash
#SBATCH --job-name=nic-semantic
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/work/cs-433/nicollier_433/users/%u/logs/%x-%j.out
# Description metrics with the multilingual-E5 semantic similarity (Kuma: the Jed venv has no torch).
# Reads the shared outputs, writes the result CSVs into your own workspace. The configurations are those
# of the reference outputs/results/descriptions.csv and catalogue_descriptions.csv.
# Usage, from your code copy: sbatch slurm/eval_semantic.sbatch
set -euo pipefail
D=/work/cs-433/nicollier_433
W=$D/users/$USER
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
# Import the package from this code copy, not from the editable install of $D/code.
export PYTHONPATH=$W/code/src
cd $W/code
python scripts/eval_descriptions.py --labels $D/data/Indexation_selection.csv --out $D/outputs \
    --results $W/out/results --semantic --configs nn vlm_fields_producer vlm_full vlm_hybrid \
    --paired nn vlm_hybrid
python scripts/eval_catalogue.py --labels $D/data/Indexation_selection.csv --meta $D/outputs/video_meta.csv \
    --out $D/outputs --results $W/out/results --semantic --configs nn vlm_hybrid
