#!/bin/bash -l
# =============================================================================
# hd_transitions.sh — SWC HPC (SLURM) job array: head-direction tuning of every
# landmark period taking part in a transition, one task per experiment
# (scripts/run_hd_transitions.py; each task writes its own cache file).
#
# Spike blobs are read straight from Ceph here instead of through the SMB
# gateway, which is what makes this much faster than the notebook on a laptop.
# Copy results/hd_transitions/*.pkl back to the laptop's OVC_ANALYSIS and the
# notebook loads them from its cache (same settings -> same file names).
#
# Usage (from the repo root on hpc-gw2, after `module load uv && uv sync` and
# copying .secrets/ next to datajoint.json):
#   mkdir -p slurm_output && sbatch scripts/hpc/hd_transitions.sh
# Status: squeue -u $USER      Log: tail -f slurm_output/hd_transitions_<job>_<task>.out
# =============================================================================

#SBATCH --job-name=hd-transitions
#SBATCH --partition=cpu_branco
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                     # FETCH_THREADS = 8 parallel blob reads (utils/dj_queries.py)
#SBATCH --mem=32G                             # the longest period (15.75 h) needs a few GB
#SBATCH --time=12:00:00
#SBATCH --array=0-2                           # one task per entry of EXPERIMENTS
#SBATCH --output=slurm_output/hd_transitions_%A_%a.out
#SBATCH --error=slurm_output/hd_transitions_%A_%a.err

set -e

EXPERIMENTS=(
    ProjectAeonOVC-2026-08-31_001
    ProjectAeonOVC-2026-09-14_001
    ProjectAeonOVC-2026-09-28_001
)
MIN_SPEED=3                                   # as in the notebook, so the cache file names match

# HPC database host and Ceph path of the blob store; these env vars take precedence over datajoint.json
# (which points at the laptop's SSH tunnel and SMB mount)
export DJ_HOST=aeondj
export DJ_PORT=3306
export DJ_STORES='{"dj_store": {"protocol": "file", "location": "/ceph/aeon/aeon/dj_store", "stage": "/ceph/aeon/aeon/dj_store"}}'
export MPLBACKEND=Agg

EXPERIMENT="${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}"
echo "Job ${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): ${EXPERIMENT}, started $(date)"

module load uv
cd "${SLURM_SUBMIT_DIR}"
uv run python scripts/run_hd_transitions.py "${EXPERIMENT}" --min-speed "${MIN_SPEED}"

echo "Finished $(date)"
