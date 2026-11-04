#!/bin/bash
#SBATCH --job-name=rwei-aggregate
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --partition=cpu_intel
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$HOME/projects/rwei-factorial-20261104/run-final"
sha256sum -c code/SHA256SUMS
"$HOME/conda-envs/rwei-factorial-20261104/bin/python" code/analyze.py --records results/factorial --legacy code/legacy_records.json --output results/analysis
