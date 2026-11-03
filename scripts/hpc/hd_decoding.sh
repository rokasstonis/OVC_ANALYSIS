#!/bin/bash -l
# =============================================================================
# hd_decoding.sh — SWC HPC (SLURM) job array: Bayesian decoding of head direction
# across landmark transitions (scripts/run_hd_decoding.py), one task per
# experiment. Uses the tuning cache of hd_transitions.sh (computed if missing).
#
# Copy results/hd_decoding/*.pkl back to the laptop's OVC_ANALYSIS and the
# notebook loads them from its cache (same settings -> same file names).
#
# Usage (from the repo root on hpc-gw2):
#   mkdir -p slurm_output && sbatch scripts/hpc/hd_decoding.sh
# or after the tuning jobs:
#   jid=$(sbatch --parsable scripts/hpc/hd_transitions.sh)
#   sbatch --dependency=afterok:${jid} scripts/hpc/hd_decoding.sh
# Status: squeue -u $USER      Log: tail -f slurm_output/hd_decoding_<job>_<task>.out
# =============================================================================

#SBATCH --job-name=hd-decoding
#SBATCH --partition=cpu_branco
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                     # FETCH_THREADS = 8 parallel blob reads (utils/dj_queries.py)
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-2                           # one task per entry of EXPERIMENTS
#SBATCH --output=slurm_output/hd_decoding_%A_%a.out
#SBATCH --error=slurm_output/hd_decoding_%A_%a.err

set -e

EXPERIMENTS=(
    ProjectAeonOVC-2026-08-31_001
    ProjectAeonOVC-2026-09-14_001
    ProjectAeonOVC-2026-09-28_001
)
MIN_SPEED=3                                   # as in the notebook and hd_transitions.sh (cache key)
MIN_MVL=0.15                                  # HD cells as the notebook's is_hd (decoding cache key)

export DJ_HOST=aeondj
export DJ_PORT=3306
export DJ_STORES='{"dj_store": {"protocol": "file", "location": "/ceph/aeon/aeon/dj_store", "stage": "/ceph/aeon/aeon/dj_store"}}'
export MPLBACKEND=Agg

EXPERIMENT="${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}"
echo "Job ${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): ${EXPERIMENT}, started $(date)"

module load uv
export UV_CACHE_DIR=/ceph/branco/Rokas/.uv_cache   # own uv cache: the module's shared one has files we can't read
cd "${SLURM_SUBMIT_DIR}"
uv run python scripts/run_hd_decoding.py "${EXPERIMENT}" --min-speed "${MIN_SPEED}" --min-mvl "${MIN_MVL}"

echo "Finished $(date)"
