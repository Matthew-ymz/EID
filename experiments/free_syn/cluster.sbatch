#!/bin/bash
#SBATCH --job-name=eid-free-syn
#SBATCH --partition=cpu_amd
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON="$HOME/conda-envs/bnu-science/bin/python"
"$PYTHON" run.py --seeds 1 --rows 400 --output "pilot-${SLURM_JOB_ID}.json"
"$PYTHON" run.py --seeds 12 --rows 8000 --output "synthetic-${SLURM_JOB_ID}.json"
