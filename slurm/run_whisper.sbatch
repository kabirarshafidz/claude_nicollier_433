#!/bin/bash
#SBATCH --job-name=nic-whisper
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%A_%a.out
# Silero VAD + Whisper large-v3-turbo (PyTorch) transcription, split over two 24 GB MIG slices (Kuma).
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
cd $D/code
python scripts/run_whisper.py --out $D/outputs --shard $SLURM_ARRAY_TASK_ID --num-shards 2
