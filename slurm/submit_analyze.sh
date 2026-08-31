#!/bin/bash
# Analyze burnin windows for all subjects in parallel.
# 21 (burnin, end) combinations x 55 subjects = 1155 tasks.
#
# Usage:
#   sbatch --account=<account> --partition=<partition> \
#          submit_analyze.sh <model> <ckpt_dir> <data_dir> [out_dir]
#
#   <model>    : sirtgp_probit | rtgp_probit | sirtgp_logit | rtgp_logit
#   <ckpt_dir> : directory containing checkpoint .pickle files
#   <data_dir> : directory containing s01.mat ... s55.mat
#   [out_dir]  : output directory for CSV files (default: results)
#
# Example:
#   sbatch --account=myaccount --partition=standard \
#          submit_analyze.sh sirtgp_probit /scratch/results/real_sirtgp_xi1_6k_checkpoint \
#          /data/eeg results

#SBATCH --job-name=rtgp_analyze
#SBATCH --time=01:00:00
#SBATCH --mem-per-cpu=32g
#SBATCH --cpus-per-task=1
#SBATCH --array=0-1154
#SBATCH --output=logs/analyze_%A_%a.out
#SBATCH --error=logs/analyze_%A_%a.err

MODEL=${1:?Usage: sbatch submit_analyze.sh <model> <ckpt_dir> <data_dir> [out_dir]}
CKPT_DIR=${2:?Usage: sbatch submit_analyze.sh <model> <ckpt_dir> <data_dir> [out_dir]}
DATA_DIR=${3:?Usage: sbatch submit_analyze.sh <model> <ckpt_dir> <data_dir> [out_dir]}
OUT_DIR=${4:-results}

WORK_DIR=${WORK_DIR:-$(dirname "$(dirname "$(realpath "$0")")")}

mkdir -p logs "$OUT_DIR"

module load python/3.9.12
module load pytorch/1.12.1

cd "$WORK_DIR"

# 21 (burnin, end) pairs
BURNINS=(0 0 0 0 0 0 1000 1000 1000 1000 1000 2000 2000 2000 2000 3000 3000 3000 4000 4000 5000)
ENDS=(1000 2000 3000 4000 5000 6000 2000 3000 4000 5000 6000 3000 4000 5000 6000 4000 5000 6000 5000 6000 6000)

COMBO_IDX=$((SLURM_ARRAY_TASK_ID / 55))
SUBJECT_ID=$((SLURM_ARRAY_TASK_ID % 55 + 1))
BURNIN=${BURNINS[$COMBO_IDX]}
END=${ENDS[$COMBO_IDX]}

echo "Model=$MODEL Subject=$SUBJECT_ID Burnin=$BURNIN End=$END"
python analysis/analyze_burnin_windows.py \
    --model      "$MODEL"      \
    --burnin     "$BURNIN"     \
    --end        "$END"        \
    --subject_id "$SUBJECT_ID" \
    --ckpt_dir   "$CKPT_DIR"   \
    --data_dir   "$DATA_DIR"   \
    --out_dir    "$OUT_DIR"
