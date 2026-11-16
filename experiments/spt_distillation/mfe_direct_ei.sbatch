#!/bin/bash
#SBATCH --job-name=mfe-direct-ei
#SBATCH --partition=cpu_intel
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=10G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
env_dir="$HOME/conda-envs/rwei-factorial-20261104"
export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="$env_dir/bin/python"
sha256sum -c SHA256SUMS
packages="$PWD/packages-$SLURM_JOB_ID"
"$python_bin" -m pip --disable-pip-version-check install --no-index --no-deps --target "$packages" \
    eid_toolbox-0.3.0-py3-none-any.whl
export PYTHONPATH="$packages"
case "${1:-full}" in
    pilot) args=(--pilot --output pilot) ;;
    full) args=(--output full) ;;
    *) exit 2 ;;
esac
"$python_bin" -u mfe_direct_ei.py --input input.json --workers "$SLURM_CPUS_PER_TASK" "${args[@]}"
