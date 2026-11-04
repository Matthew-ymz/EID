#!/bin/bash
#SBATCH --job-name=rwei-factorial
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --partition=cpu_intel
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:30:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$HOME/projects/rwei-factorial-20261104/run-final"
TASK_ID="$SLURM_ARRAY_TASK_ID"
printf -v TASK_NAME 'task_%03d.json' "$TASK_ID"
"$HOME/conda-envs/rwei-factorial-20261104/bin/python" code/run.py --task "$TASK_ID" --truth code/truth.json --output "results/factorial/$TASK_NAME"
