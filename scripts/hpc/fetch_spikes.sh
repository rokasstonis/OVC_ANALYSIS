#!/bin/bash -l
# =============================================================================
# fetch_spikes.sh — SWC HPC (SLURM): fetch spike times + bombcell labels of the
# global units with a 'good' entry (scripts/fetching/fetch_spikes.py; edit the
# settings at the top of that file: EXPERIMENT_NAME, PARAMSET_ID, BLOCK).
#
# Spike blobs are read straight from Ceph here instead of through the SMB
# gateway. The result is one file, results/spikes/<experiment>__ps<id>__good.pkl;
# copy it to the laptop's OVC_ANALYSIS and load it with pd.read_pickle:
#   rsync -av hpc-gw2:<HPC OVC_ANALYSIS>/results/spikes/ results/spikes/
#
# Usage (from the repo root on hpc-gw2, after `module load uv && uv sync` and
# copying .secrets/ next to datajoint.json):
#   mkdir -p slurm_output && sbatch scripts/hpc/fetch_spikes.sh
# Status: squeue -u $USER      Log: tail -f slurm_output/fetch_spikes_<job>.out
# =============================================================================

#SBATCH --job-name=fetch-spikes
#SBATCH --partition=cpu_branco
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G                             # all spike times of the selected units in memory at once
#SBATCH --time=12:00:00
#SBATCH --output=slurm_output/fetch_spikes_%j.out
#SBATCH --error=slurm_output/fetch_spikes_%j.err

set -e

# HPC database host and Ceph path of the blob store; these env vars take precedence over datajoint.json
# (which points at the laptop's SSH tunnel and SMB mount)
export DJ_HOST=aeondj
export DJ_PORT=3306
export DJ_STORES='{"dj_store": {"protocol": "file", "location": "/ceph/aeon/aeon/dj_store", "stage": "/ceph/aeon/aeon/dj_store"}}'

echo "Job ${SLURM_JOB_ID} on $(hostname), started $(date)"

module load uv
cd "${SLURM_SUBMIT_DIR}"
uv run python scripts/fetching/fetch_spikes.py

echo "Finished $(date)"
