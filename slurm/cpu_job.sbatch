#!/bin/bash
#SBATCH --job-name=nic-cpu
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/work/cs-433/nicollier_433/outputs/logs/%x-%j.out
# Generic CPU job on Jed: sbatch slurm/cpu_job.sbatch python scripts/<script>.py <args>
set -euo pipefail
D=/work/cs-433/nicollier_433
module load gcc/13.2.0 python/3.11.7
source $D/venv-jed/bin/activate
cd $D/code
"$@"
