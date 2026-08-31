#!/bin/bash
# Submit MCMC chains as a SLURM array job.
# 55 subjects x 3 chains = 165 tasks total.
# Task index encodes: SUBJECT_ID = task_id / 3 + 1, CHAIN_ID = task_id % 3
#
# Usage:
#   sbatch --account=<account> --partition=<partition> \
#          submit_mcmc.sh <model> <data_dir> <out_dir>
#
#   <model>    : sirtgp_probit | rtgp_probit | sirtgp_logit | rtgp_logit
#   <data_dir> : directory containing s01.mat ... s55.mat
#   <out_dir>  : directory for checkpoints and samples (created if needed)
#
# Example:
#   sbatch --account=myaccount --partition=standard \
#          submit_mcmc.sh sirtgp_probit /data/eeg /scratch/results

#SBATCH --job-name=rtgp_mcmc
#SBATCH --time=08:00:00
#SBATCH --mem-per-cpu=40g
#SBATCH --cpus-per-task=1
#SBATCH --array=0-164
#SBATCH --output=logs/mcmc_%A_%a.out
#SBATCH --error=logs/mcmc_%A_%a.err

MODEL=${1:?Usage: sbatch submit_mcmc.sh <model> <data_dir> <out_dir>}
DATA_DIR=${2:?Usage: sbatch submit_mcmc.sh <model> <data_dir> <out_dir>}
OUT_DIR=${3:?Usage: sbatch submit_mcmc.sh <model> <data_dir> <out_dir>}

WORK_DIR=${WORK_DIR:-$(dirname "$(dirname "$(realpath "$0")")")}

mkdir -p logs "$OUT_DIR"

# Load modules — adjust to your cluster's module system
module load python/3.9.12
module load pytorch/1.12.1
module load R/4.2.0   # required for R RNG seed reproducibility

cd "$WORK_DIR"

SUBJECT_ID=$((SLURM_ARRAY_TASK_ID / 3 + 1))
CHAIN_ID=$((SLURM_ARRAY_TASK_ID % 3))

echo "Model=$MODEL Subject=$SUBJECT_ID Chain=$CHAIN_ID"
python "run/run_${MODEL}.py" \
    --subject_id "$SUBJECT_ID" \
    --chain_id   "$CHAIN_ID"   \
    --data_dir   "$DATA_DIR"   \
    --out_dir    "$OUT_DIR"
