#!/bin/bash
#SBATCH --job-name=rwei-env
#SBATCH --account=d_student
#SBATCH --qos=normal
#SBATCH --partition=cpu_intel
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source /share/apps/miniconda23/etc/profile.d/conda.sh
TASK_ENV="$HOME/conda-envs/rwei-factorial-20261104"
conda create --yes --prefix "$TASK_ENV" --override-channels -c conda-forge python=3.11 numpy=1.26.4 scipy=1.11.4 pandas=2.1.4 scikit-learn=1.5.2 matplotlib=3.9 pip
"$TASK_ENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.4.1+cpu'
"$TASK_ENV/bin/python" -c 'import numpy,scipy,pandas,sklearn,matplotlib,torch; print("VERSIONS",numpy.__version__,scipy.__version__,pandas.__version__,sklearn.__version__,matplotlib.__version__,torch.__version__)'
conda list --prefix "$TASK_ENV" --explicit > "$HOME/projects/rwei-factorial-20261104/logs/conda-explicit.txt"
"$TASK_ENV/bin/python" -m pip freeze > "$HOME/projects/rwei-factorial-20261104/logs/pip-freeze.txt"
