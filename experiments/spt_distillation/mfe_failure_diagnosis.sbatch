#!/bin/bash
#SBATCH --job-name=mfe-diagnosis
#SBATCH --partition=cpu_intel
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
source_dir="$HOME/projects/eid-mfe-distill-20261115.mDEJfn"
env_dir="$HOME/conda-envs/rwei-factorial-20261104"
export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$source_dir/eid_toolbox-0.3.0-py3-none-any.whl"
python_bin="$env_dir/bin/python"
(cd "$source_dir" && sha256sum -c SHA256SUMS)
sha256sum -c SHA256SUMS
case "${1:?provide a registered stage}" in
    test)
        sha256sum -c EVALUATION_SHA256SUMS
        "$python_bin" -u mfe_failure_evaluate.py --source "$source_dir" --output run --workers "$SLURM_CPUS_PER_TASK"
        ;;
    *)
        "$python_bin" -u mfe_failure_diagnosis.py "$1" --source "$source_dir" --workers "$SLURM_CPUS_PER_TASK"
        ;;
esac
