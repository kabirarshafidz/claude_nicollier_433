#!/bin/bash
#SBATCH --job-name=nic-catvlm
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%j.out
# Zero-shot tape category evidence (Qwen3-VL-8B), 6 chunks per tape (Kuma).
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
cd $D/code
python scripts/run_category_vlm.py --meta $D/outputs/video_meta.csv --out $D/outputs
