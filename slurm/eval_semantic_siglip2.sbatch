#!/bin/bash
#SBATCH --job-name=nic-semsig
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/work/cs-433/nicollier_433/users/%u/logs/%x-%j.out
# Description metrics with the SigLIP 2 text encoder (robustness check of the E5 semantic similarity).
# Same configurations as slurm/eval_semantic.sbatch; writes descriptions_siglip2.csv and
# catalogue_descriptions_siglip2.csv into your own workspace. Kuma: the Jed venv has no torch.
# Usage, from your code copy: sbatch slurm/eval_semantic_siglip2.sbatch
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
    --results $W/out/results --semantic --text-model siglip2 --configs nn vlm_fields_producer vlm_full vlm_hybrid \
    --paired nn vlm_hybrid
python scripts/eval_catalogue.py --labels $D/data/Indexation_selection.csv --meta $D/outputs/video_meta.csv \
    --out $D/outputs --results $W/out/results --semantic --text-model siglip2 --configs nn vlm_hybrid
