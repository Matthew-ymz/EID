#!/bin/bash
#SBATCH --job-name=eid031-repro
#SBATCH --partition=cpu_intel
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
task="${SLURM_ARRAY_TASK_ID:?}"
stage="${1:?}"
case "$stage" in
  smoke) args=(--smoke);;
  records) args=();;
  *) exit 2;;
esac
printf -v out '%s/task_%03d.json' "$stage" "$task"
if [[ -s "$out" ]]; then
  exit 0
fi
"$HOME/conda-envs/rwei-factorial-20261104/bin/python" \
  experiments/rwei_factorial/eid_reproduction/reproduce.py \
  --task "$task" --output "$out" "${args[@]}"
