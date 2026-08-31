#!/bin/bash
# Generate per-chain est.pickle result files for all 55 subjects.
#
# Usage:
#   sbatch --account=<account> --partition=<partition> \
#          submit_est_pickles.sh <model> <data_dir> <ckpt_base_dir> [out_dir]
#
#   <model>         : sirtgp | rtgp | sirtgp_logit | rtgp_logit
#   <data_dir>      : directory containing s01.mat ... s55.mat
#   <ckpt_base_dir> : base directory containing the checkpoint subdirectories
#                     (e.g. the directory that contains real_sirtgp_xi1_6k_checkpoint/)
#   [out_dir]       : output directory for est.pickle files (default: results/est_pickles)
#
# Example:
#   sbatch --account=myaccount --partition=standard \
#          submit_est_pickles.sh sirtgp /data/eeg /scratch/results results/est_pickles

#SBATCH --job-name=rtgp_est
#SBATCH --time=04:00:00
#SBATCH --mem-per-cpu=32g
#SBATCH --cpus-per-task=1
#SBATCH --array=1-55
#SBATCH --output=logs/est_%A_%a.out
#SBATCH --error=logs/est_%A_%a.err

MODEL=${1:?Usage: sbatch submit_est_pickles.sh <model> <data_dir> <ckpt_base_dir> [out_dir]}
DATA_DIR=${2:?Usage: sbatch submit_est_pickles.sh <model> <data_dir> <ckpt_base_dir> [out_dir]}
CKPT_BASE_DIR=${3:?Usage: sbatch submit_est_pickles.sh <model> <data_dir> <ckpt_base_dir> [out_dir]}
OUT_DIR=${4:-results/est_pickles}

WORK_DIR=${WORK_DIR:-$(dirname "$(dirname "$(realpath "$0")")")}

mkdir -p logs "$OUT_DIR"

module load python/3.9.12
module load pytorch/1.12.1

cd "$WORK_DIR"

echo "Model=$MODEL Subject=$SLURM_ARRAY_TASK_ID"
python analysis/make_est_pickles.py \
    --model         "$MODEL"              \
    --data_dir      "$DATA_DIR"           \
    --ckpt_base_dir "$CKPT_BASE_DIR"      \
    --out_dir       "$OUT_DIR"            \
    --subject_id    "$SLURM_ARRAY_TASK_ID"
