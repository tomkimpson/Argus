#!/bin/bash
# Detection-statistic spec Phase 2 (tasks 2.1, 2.2): multi-start ε = 0 fit on one A100,
# from a pinned worktree. ARGS is passed to optimise.py verbatim, e.g.
#   sbatch --export=ALL,REPO=<worktree>,ARGS="--tag subset3 --names B1855+09,J0030+0451,J0613-0200 --n-box 4 --n-single 4" \
#       workflows/ng15_nb/stat/fit/slurm/fit.sh
#   sbatch --time=2-00:00:00 --export=ALL,REPO=<worktree>,ARGS="--tag ng15" workflows/ng15_nb/stat/fit/slurm/fit.sh
# Resubmitting the same --tag resumes from its checkpoint. Tracked results land in
# $REPO/workflows/ng15_nb/results/stat/fit/<tag>/; the checkpoint in the main checkout's
# gitignored outputs/stat/fit/<tag>/.

#SBATCH --job-name=ng15nb-stat-fit
#SBATCH --account=oz022
#SBATCH --partition=milan-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-08:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --export=ALL
#SBATCH --chdir=/fred/oz022/tkimpson/Argus
#SBATCH --output=/fred/oz022/tkimpson/Argus/workflows/ng15_nb/outputs/logfiles/stat_fit_%j.out

set -euo pipefail
REPO="${REPO:?set REPO to the pinned worktree}"
ARGS="${ARGS:?set ARGS (at least --tag)}"
source /fred/oz022/tkimpson/miniconda3/etc/profile.d/conda.sh
conda activate Argus
export PYTHONPATH="${REPO}/python:${REPO}"  # the editable install points at the main checkout
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NG15_INGEST_DIR=/fred/oz022/tkimpson/Argus/workflows/ng15_nb/data/ingest  # gitignored
echo "repo ${REPO} @ $(git -C "${REPO}" rev-parse HEAD); args ${ARGS}"
nvidia-smi -L
python -c "import argus; print('argus from:', argus.__file__)"
cd "${REPO}"
# shellcheck disable=SC2086
time python -u workflows/ng15_nb/stat/fit/optimise.py ${ARGS}
