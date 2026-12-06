#!/bin/bash
#SBATCH --job-name=nic-judge
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%A_%a.out
# Zero-shot boundary judge (Qwen3-VL-8B) on every boundary candidate (Kuma).
# Second judge: sbatch --export=ALL,VARIANT=v2 slurm/judge_boundaries.sbatch
# Pilot on the rows chosen by scripts/judge_pilot.py select:
#   sbatch --array=0 --export=ALL,ROWS=/work/cs-433/nicollier_433/outputs/boundary_judge_pilot/rows.npy,NUM_SHARDS=1 slurm/judge_boundaries.sbatch
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
cd $D/code
python scripts/judge_boundaries.py --out $D/outputs --shard $SLURM_ARRAY_TASK_ID --num-shards ${NUM_SHARDS:-4} \
    --variant ${VARIANT:-v1} ${ROWS:+--rows $ROWS}
