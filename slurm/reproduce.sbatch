#!/bin/bash
#SBATCH --job-name=nic-repro
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/work/cs-433/nicollier_433/users/%u/logs/%x-%j.out
# Reproduce the CPU stages of the pipeline, from the candidate table to the
# scores of the catalogue, from the shared signals (frames, TransNetV2,
# SigLIP 2, Whisper, judge, ... computed once), in a private folder $W/repro,
# then compare the result tables with a reference folder.
# Not rerun: the GPU stages (signal extraction, zero-shot judge, descriptions)
# and the producer classifier and the composition of the descriptions
# (predict_producer.py, compose_descriptions.py); their outputs are read from
# the shared outputs/ through symbolic links.
# Usage, from your code copy on Jed:
#   sbatch slurm/reproduce.sbatch [reference results folder]
# (default reference: Elias's reproduction, users/rafoul/repro/results;
# another code copy: sbatch --export=ALL,CODE=<folder> slurm/reproduce.sbatch)
set -euo pipefail
D=/work/cs-433/nicollier_433
W=$D/users/$USER
CODE=${CODE:-$W/code}
R=$W/repro
REF=${1:-$D/users/rafoul/repro/results}
LABELS=$D/data/Indexation_selection.csv
META=$D/outputs/video_meta.csv
INPUTS=(frames transnet siglip whisper speech_emb faces audio_events captions boundary_judge boundary_judge_v2
    category_vlm text describe describe_pred)
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
# Import the package from this code copy, not from the editable install of $D/code.
export PYTHONPATH=$CODE/src
cd $CODE

# Inputs: read-only links to the shared signals. Outputs: real folders of $R only,
# so nothing is ever written in the shared outputs/ (never use $W/out here:
# $W/out/cache is a link to the shared cache).
mkdir -p "$R"
for d in "${INPUTS[@]}"; do ln -sfn "$D/outputs/$d" "$R/$d"; done
for d in cache results catalogue models; do
    if [ -L "$R/$d" ]; then echo "error: $R/$d is a link, it must be a real folder" >&2; exit 1; fi
    mkdir -p "$R/$d"
done
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "1/9 candidate table (all features) and boundary baselines B3, B4"
python scripts/train_boundaries.py --labels $LABELS --meta $META --out $R --rebuild
step "2/9 frame-level baselines B0 to B2"
python scripts/eval_baselines.py --labels $LABELS --meta $META --frames $R/frames --out $R/results
step "3/9 final boundary model, GB-bag on base + judge, CV seeds 0 to 4"
for SEED in 0 1 2 3 4; do
    python scripts/compare_feature_sets.py --labels $LABELS --meta $META --out $R --mode base --kind GB-bag \
        --extra judge --seed $SEED
done
step "4/9 categories on the archivists' segments"
python scripts/train_categories.py --labels $LABELS --meta $META --out $R
step "5/9 end to end: predicted segments and categories, final models"
python scripts/pipeline_e2e.py --labels $LABELS --meta $META --out $R
step "6/9 descriptions on the archivists' segments"
python scripts/eval_descriptions.py --labels $LABELS --out $R --configs nn vlm_fields_producer vlm_full vlm_hybrid
step "7/9 catalogue with the final descriptions (D6, vlm_hybrid)"
python scripts/write_catalogue.py --meta $META --out $R --descriptions $R/describe_pred/vlm_hybrid.json
python scripts/check_catalogue.py --labels $LABELS --meta $META --catalogue $R/catalogue/catalogue_described.xlsx
step "8/9 descriptions of the catalogue"
python scripts/eval_catalogue.py --labels $LABELS --meta $META --out $R --configs nn vlm_hybrid
step "9/9 comparison with the reference $REF"
python scripts/compare_results.py --reference "$REF" --reproduced $R/results
