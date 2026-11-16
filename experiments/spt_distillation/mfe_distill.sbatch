#!/bin/bash
#SBATCH --job-name=mfe-distill
#SBATCH --partition=cpu_intel
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
env_dir="${MFE_CPU_ENV:-$HOME/conda-envs/rwei-factorial-20261104}"
export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="$env_dir/bin/python"
export PYTHONPATH="$PWD/eid_toolbox-0.3.0-py3-none-any.whl"
sha256sum -c SHA256SUMS
"$python_bin" -c 'import numpy, scipy, torch; from importlib.metadata import version; print("NumPy", numpy.__version__, "SciPy", scipy.__version__, "PyTorch", torch.__version__, "EID", version("eid-toolbox"))'

case "${1:?expected pilot, formal, or score}" in
    pilot | formal)
        "$python_bin" -u mfe_distill.py "$1" --cache cache --run run --tree accepted_spt.json \
            --workers "$SLURM_CPUS_PER_TASK"
        ;;
    score)
        sha256sum -c TEST_SHA256SUMS
        "$python_bin" -u mfe_distill_evaluate.py --cache cache --run run
        ;;
    *) exit 2 ;;
esac
