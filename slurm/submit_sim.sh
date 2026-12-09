#!/bin/bash
# Fit one method to all replicates of one simulation setting (replicates run in parallel).
#
# Usage:
#   sbatch --account=<account> --partition=<partition> \
#          slurm/submit_sim.sh <method> <peak_ratio> <sigma_2> <tau_2> [n_sim]
#
#   <method> : SIRTGP_probit | SRTGP_probit | SIRTGP_logit | SRTGP_logit   (run_sim_rtgp.py)
#              SSTGP | SISTGP                                              (run_sim_stgp.py)
#              ML  (LR, SVC, RF, XGB, EEGNet, SWLDA)                         (run_sim_ml.py)
#
# Optional environment variables: DATA_DIR (default data/sim), OUT_DIR (default results/sim)
#
# Example: all four RTGP variants for one setting
#   for m in SIRTGP_probit SRTGP_probit SIRTGP_logit SRTGP_logit; do
#     sbatch --account=myaccount --partition=standard slurm/submit_sim.sh $m 3.0 20 9
#   done

#SBATCH --job-name=sim_fit
#SBATCH --time=50:00:00
#SBATCH --mem-per-cpu=600M
#SBATCH --cpus-per-task=10
#SBATCH --output=logs/sim_%j.out
#SBATCH --error=logs/sim_%j.err

USAGE="Usage: sbatch submit_sim.sh <method> <peak_ratio> <sigma_2> <tau_2> [n_sim]"
METHOD=${1:?$USAGE}
PR=${2:?$USAGE}
SIGMA2=${3:?$USAGE}
TAU2=${4:?$USAGE}
N_SIM=${5:-50}

WORK_DIR=${WORK_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}
DATA_DIR=${DATA_DIR:-$WORK_DIR/data/sim}
OUT_DIR=${OUT_DIR:-$WORK_DIR/results/sim}
NPROC=${SLURM_CPUS_PER_TASK:-1}

# Load modules — adjust to your cluster's module system
module load python/3.9.12
module load pytorch/1.12.1
module load R/4.2.0   # rpy2 / BayesGPfit / pgdraw

cd "$WORK_DIR"
mkdir -p logs

# One thread per worker process; replicates are parallelised across processes.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COMMON=(--n_sim "$N_SIM" --process "$NPROC" --data_dir "$DATA_DIR" --out_dir "$OUT_DIR")

case "$METHOD" in
    SIRTGP_probit|SRTGP_probit|SIRTGP_logit|SRTGP_logit)
        python simulation/run_sim_rtgp.py "$PR" "$SIGMA2" "$TAU2" --method "$METHOD" "${COMMON[@]}" ;;
    SSTGP|SISTGP)
        python simulation/run_sim_stgp.py "$PR" "$SIGMA2" "$TAU2" --method "$METHOD" "${COMMON[@]}" ;;
    ML)
        python simulation/run_sim_ml.py "$PR" "$SIGMA2" "$TAU2" "${COMMON[@]}" ;;
    *)
        echo "Unknown method: $METHOD"; echo "$USAGE"; exit 1 ;;
esac
