#!/bin/bash
#SBATCH --job-name=nic-audio
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%A_%a.out
# Audio event probabilities (AST, AudioSet), 4 shards (Kuma).
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
cd $D/code
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
python scripts/run_audio_events.py --out $D/outputs --shard $SLURM_ARRAY_TASK_ID --num-shards 4
