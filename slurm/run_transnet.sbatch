#!/bin/bash
#SBATCH --job-name=nic-transnet
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%j.out
# TransNetV2 scores for every frame, on a 24 GB MIG slice of an H100 (Kuma).
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
cd $D/code
export HF_HOME=$D/hf_cache
python scripts/run_transnet.py --out $D/outputs --batch 64
