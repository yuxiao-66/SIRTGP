#!/bin/bash
# Compute accuracy curves (15 sequences) for each subject and chain from the MCMC checkpoints.
# One task per subject: 55 tasks total.
#
# Usage (from the repository root):
#   sbatch --account=<account> --partition=<partition> \
#          slurm/submit_accu_curves.sh <model> <data_dir> <ckpt_base_dir> [out_dir]
#
#   <model>         : sirtgp | rtgp | sirtgp_logit | rtgp_logit
#   <data_dir>      : directory containing s01.mat ... s55.mat
#   <ckpt_base_dir> : the <out_dir> given to slurm/submit_mcmc.sh
#   [out_dir]       : default output/real/accu_curves
#
# Example:
#   sbatch --account=myaccount --partition=standard \
#          slurm/submit_accu_curves.sh sirtgp /data/eeg /scratch/results

#SBATCH --job-name=accu_curve
#SBATCH --time=04:00:00
#SBATCH --mem=32g
#SBATCH --cpus-per-task=4
#SBATCH --array=1-55
#SBATCH --output=logs/accu_curve_%A_%a.out
#SBATCH --error=logs/accu_curve_%A_%a.err

USAGE="Usage: sbatch submit_accu_curves.sh <model> <data_dir> <ckpt_base_dir> [out_dir]"
MODEL=${1:?$USAGE}
DATA_DIR=${2:?$USAGE}
CKPT_BASE_DIR=${3:?$USAGE}
OUT_DIR=${4:-output/real/accu_curves}

WORK_DIR=${WORK_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}

# Load modules — adjust to your cluster's module system
module load python/3.9.12
module load pytorch/1.12.1

cd "$WORK_DIR"
mkdir -p logs

python analysis/compute_accu_curves.py \
    --model         "$MODEL" \
    --subject_id    "$SLURM_ARRAY_TASK_ID" \
    --data_dir      "$DATA_DIR" \
    --ckpt_base_dir "$CKPT_BASE_DIR" \
    --out_dir       "$OUT_DIR"
