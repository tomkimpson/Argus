#!/bin/bash
# Detection-statistic spec task 4.4 (F6, diagnostic only) on one A100, from a pinned worktree.
#   MODE=check            mapping checks, 3 Argus probe draws vs stored lnL, first-batch timing
#   MODE=full BATCH=B     Argus lnL on the 2000 thinned Discovery OU-14 v3 eps=0 draws
# Pass the worktree, the working directory and the log path on the command line, so nothing
# is written into another checkout:
#   sbatch --chdir=<wt> --output=<wt>/workflows/ng15_nb/outputs/logfiles/amp_diag_%j.out \
#       --export=ALL,REPO=<wt>,MODE=check workflows/ng15_nb/stat/amplitude/slurm/discovery_lnl.sh
# Outputs land in $REPO/workflows/ng15_nb/results/stat/amplitude/diag_discovery/.

#SBATCH --job-name=ng15nb-amp-diag
#SBATCH --account=oz022
#SBATCH --partition=milan-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --export=ALL

set -euo pipefail
REPO="${REPO:?set REPO to the pinned worktree}"
MODE="${MODE:-check}"
source /fred/oz022/tkimpson/miniconda3/etc/profile.d/conda.sh
conda activate Argus
export PYTHONPATH="${REPO}/python:${REPO}"  # the editable install points at the main checkout
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NG15_INGEST_DIR=/fred/oz022/tkimpson/Argus/workflows/ng15_nb/data/ingest  # gitignored, read only
echo "repo ${REPO} @ $(git -C "${REPO}" rev-parse HEAD); mode ${MODE}"
nvidia-smi -L
python -c "import argus; print('argus from:', argus.__file__)"
cd "${REPO}"
time python -u workflows/ng15_nb/stat/amplitude/discovery_lnl.py "${MODE}" --batch "${BATCH:-32}"
