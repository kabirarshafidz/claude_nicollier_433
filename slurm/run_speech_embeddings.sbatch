#!/bin/bash
#SBATCH --job-name=nic-speechemb
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --time=06:00:00
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%j.out
# WavLM speaker and multilingual-E5 transcript embeddings of the speech chunks (Kuma).
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
cd $D/code
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
python scripts/run_speech_embeddings.py --out $D/outputs
