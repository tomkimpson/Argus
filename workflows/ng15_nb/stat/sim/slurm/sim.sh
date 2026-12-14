#!/bin/bash
# Detection-statistic spec Phase 3 on one A100 per task, from a pinned worktree.
#   MODE=verify                     task 3.2's verify clauses (verify_sim.py)
#   MODE=smoke                      one HD simulation end to end into outputs/stat/null_smoke/
#   MODE=array  (with --array=0-39) tasks 3.3/3.4: task t < 20 runs CURN sims 10t..10t+9,
#                                   t >= 20 runs HD sims 10(t-20)..+9; resumable per sim
#   MODE=curn_ext (with --array=0-79) the K3 extension (spec §12 2026-12-15 (h)): task t
#                                   runs CURN sims 200+10t..+9, the same seeded scheme
#   sbatch --export=ALL,REPO=<worktree>,MODE=verify workflows/ng15_nb/stat/sim/slurm/sim.sh
# Tracked results land in $REPO/workflows/ng15_nb/results/stat/null/; per-sim archives in
# $REPO's gitignored workflows/ng15_nb/outputs/stat/null/. Logs: pass --output.

#SBATCH --job-name=ng15nb-stat-sim
#SBATCH --account=oz022
#SBATCH --partition=milan-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --export=ALL

set -euo pipefail
REPO="${REPO:?set REPO to the pinned worktree}"
MODE="${MODE:?set MODE}"
source /fred/oz022/tkimpson/miniconda3/etc/profile.d/conda.sh
conda activate Argus
export PYTHONPATH="${REPO}/python:${REPO}"  # the editable install points at the main checkout
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NG15_INGEST_DIR=/fred/oz022/tkimpson/Argus/workflows/ng15_nb/data/ingest  # gitignored
echo "repo ${REPO} @ $(git -C "${REPO}" rev-parse HEAD); mode ${MODE}"
nvidia-smi -L
python -c "import argus; print('argus from:', argus.__file__)"
cd "${REPO}"
S=workflows/ng15_nb/stat/sim
case "${MODE}" in
verify) time python -u ${S}/verify_sim.py ;;
smoke)
    time python -u ${S}/sim_job.py --kind hd --start 0 --count 1 \
        --out-root workflows/ng15_nb/outputs/stat/null_smoke ;;
array)
    T=${SLURM_ARRAY_TASK_ID:?}
    if (( T < 20 )); then KIND=curn; START=$((10 * T)); else KIND=hd; START=$((10 * (T - 20))); fi
    time python -u ${S}/sim_job.py --kind ${KIND} --start ${START} --count 10 ;;
curn_ext)
    T=${SLURM_ARRAY_TASK_ID:?}
    time python -u ${S}/sim_job.py --kind curn --start $((200 + 10 * T)) --count 10 ;;
*) echo "unknown MODE ${MODE}"; exit 2 ;;
esac
