#!/bin/bash
#SBATCH --job-name=nic-baselines
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/work/cs-433/nicollier_433/users/%u/logs/%x-%j.out
# Boundary baselines B0 to B4 on the five CV splits of the classifiers (seeds 0
# to 4), in a private folder $W/baselines, from the shared signals and the
# candidate table of the reproduction (read-only links); then their mean and
# standard deviation over the splits (results/baselines_seeds.csv).
# Usage, from your code copy on Jed:
#   sbatch slurm/baselines_seeds.sbatch
# (another code copy: sbatch --export=ALL,CODE=<folder> slurm/baselines_seeds.sbatch;
# another candidate table: --export=ALL,CACHE=<folder with candidates.pkl>;
# another output folder, e.g. on /scratch when /work is full: --export=ALL,OUT=<folder>
# together with --output=<folder>/%x-%j.out)
set -euo pipefail
D=/work/cs-433/nicollier_433
W=$D/users/$USER
CODE=${CODE:-$W/code}
CACHE=${CACHE:-$D/users/rafoul/repro/cache}
R=${OUT:-$W/baselines}
LABELS=$D/data/Indexation_selection.csv
META=$D/outputs/video_meta.csv
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
# Import the package from this code copy, not from the editable install of $D/code.
export PYTHONPATH=$CODE/src
cd $CODE

# The candidate table is only read (no --rebuild): never build it into the linked folder.
if [ ! -f "$CACHE/candidates.pkl" ]; then echo "error: no candidates.pkl in $CACHE" >&2; exit 1; fi
if [ -e "$R/results" ] && [ -L "$R/results" ]; then echo "error: $R/results is a link" >&2; exit 1; fi
mkdir -p "$R/results"
for d in frames transnet siglip whisper; do ln -sfn "$D/outputs/$d" "$R/$d"; done
ln -sfn "$CACHE" "$R/cache"
for SEED in 0 1 2 3 4; do
    echo; echo "=== $(date +%H:%M:%S) CV seed $SEED"
    python scripts/train_boundaries.py --labels $LABELS --meta $META --out $R --baselines-only --seed $SEED
    python scripts/eval_baselines.py --labels $LABELS --meta $META --frames $R/frames --out $R/results --seed $SEED
done
echo; echo "=== $(date +%H:%M:%S) mean and standard deviation over the five splits"
python scripts/summarize_baselines.py --results-dir $R/results
