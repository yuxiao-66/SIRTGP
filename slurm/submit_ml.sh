#!/bin/bash
# Run the competing machine-learning methods on real EEG data as a SLURM array job.
# One task per subject: 55 tasks total.
#
# Usage (from the repository root):
#   sbatch --account=<account> --partition=<partition> \
#          slurm/submit_ml.sh <data_dir> <out_dir> [methods...]
#
#   <data_dir> : directory containing s01.mat ... s55.mat
#   <out_dir>  : results go to <out_dir>/real_ml/
#   [methods]  : any of LR SVC RF XGB EEGNet SWLDA (default: all)
#
# Example:
#   sbatch --account=myaccount --partition=standard \
#          slurm/submit_ml.sh /data/eeg /scratch/results

#SBATCH --job-name=rtgp_ml
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=8g
#SBATCH --cpus-per-task=4
#SBATCH --array=1-55
#SBATCH --output=logs/ml_%A_%a.out
#SBATCH --error=logs/ml_%A_%a.err

USAGE="Usage: sbatch submit_ml.sh <data_dir> <out_dir> [methods...]"
DATA_DIR=${1:?$USAGE}
OUT_DIR=${2:?$USAGE}
shift 2
METHODS=("$@")

WORK_DIR=${WORK_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}

# Load modules — adjust to your cluster's module system
module load python/3.9.12

cd "$WORK_DIR"
mkdir -p logs "$OUT_DIR"

echo "Subject=$SLURM_ARRAY_TASK_ID"
python run/run_ml.py \
    --subject_id "$SLURM_ARRAY_TASK_ID" \
    --data_dir   "$DATA_DIR" \
    --out_dir    "$OUT_DIR" \
    ${METHODS[@]:+--methods "${METHODS[@]}"}
