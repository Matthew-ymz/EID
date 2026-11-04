#!/bin/bash
#SBATCH --job-name=rwei-smoke
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --partition=cpu_intel
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$HOME/projects/rwei-factorial-20261104/run-final"
PY="$HOME/conda-envs/rwei-factorial-20261104/bin/python"
sha256sum -c code/SHA256SUMS
"$PY" code/run.py --task 0 --truth code/truth.json --output results/smoke/task_000.json
"$PY" code/run.py --task 270 --truth code/truth.json --output results/smoke/task_270.json
"$PY" code/run.py --task 810 --truth code/truth.json --output results/smoke/task_810.json
