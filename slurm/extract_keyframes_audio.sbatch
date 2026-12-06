#!/bin/bash
#SBATCH --job-name=nic-keyaudio
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --time=06:00:00
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%j.out
# Keyframes (1 per second, JPEG) and 16 kHz audio, on the Jed CPU cluster.
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
cd $D/code
export OMP_NUM_THREADS=1
python scripts/extract_keyframes_audio.py --videos $D/data/videos --out $D/outputs --workers 36
