#!/bin/bash
# Generate simulated datasets for one (peak_ratio, sigma_2, tau_2) setting.
#
# Usage:
#   sbatch --account=<account> --partition=<partition> \
#          slurm/submit_sim_data.sh <peak_ratio> <sigma_2> <tau_2> [n_sim] [data_dir]
#
# Example: the 7 settings in the paper (baseline 2.5 / 20 / 9, one factor varied at a time)
#   for s in "2.5 20 9" "3.0 20 9" "3.5 20 9" "2.5 25 9" "2.5 40 9" "2.5 20 1" "2.5 20 4"; do
#     sbatch --account=myaccount --partition=standard slurm/submit_sim_data.sh $s
#   done

#SBATCH --job-name=sim_data
#SBATCH --time=02:00:00
#SBATCH --mem-per-cpu=4g
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/sim_data_%j.out
#SBATCH --error=logs/sim_data_%j.err

USAGE="Usage: sbatch submit_sim_data.sh <peak_ratio> <sigma_2> <tau_2> [n_sim] [data_dir]"
PR=${1:?$USAGE}
SIGMA2=${2:?$USAGE}
TAU2=${3:?$USAGE}
N_SIM=${4:-50}

WORK_DIR=${WORK_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}
DATA_DIR=${5:-$WORK_DIR/data/sim}

# Load modules — adjust to your cluster's module system
module load python/3.9.12
module load pytorch/1.12.1

cd "$WORK_DIR"
mkdir -p logs

python simulation/gen_sim_data.py 19 5 "$PR" "$SIGMA2" "$TAU2" \
    --n_sim "$N_SIM" --out_dir "$DATA_DIR"
