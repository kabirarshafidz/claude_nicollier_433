#!/bin/bash
#SBATCH --job-name=nic-describe
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%A_%a.out
# Qwen3-VL-8B descriptions, split over two 24 GB MIG slices (Kuma).
# Usage: sbatch slurm/describe.sbatch <config> [<config> ...]   (run in order)
# Predicted segments (catalogue), 4 shards:
#   sbatch --array=0-3 --export=ALL,SEGMENTS=pred,NUM_SHARDS=4 slurm/describe.sbatch ocr vlm_fields
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv/bin/activate
export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1
cd $D/code
for config in "$@"; do
  python scripts/describe_segments.py --labels $D/data/Indexation_selection.csv --meta $D/outputs/video_meta.csv \
      --out $D/outputs --config "$config" --segments "${SEGMENTS:-oracle}" \
      --shard $SLURM_ARRAY_TASK_ID --num-shards ${NUM_SHARDS:-2}
done
