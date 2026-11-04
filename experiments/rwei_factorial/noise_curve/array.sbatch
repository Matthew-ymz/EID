#!/bin/bash
#SBATCH --job-name=rwei-noise
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --partition=cpu_intel
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$HOME/projects/rwei-factorial-20261104/noise-curve"
printf -v NAME 'task_%03d.json' "$SLURM_ARRAY_TASK_ID"
"$HOME/conda-envs/rwei-factorial-20261104/bin/python" code/run_noise.py --task "$SLURM_ARRAY_TASK_ID" --truth code/truth_noise.json --output "results/records/$NAME"
