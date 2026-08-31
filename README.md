# SIRTGP: Sparse Interaction Regularized Time-varying Gaussian Process

## Overview

This repository contains the implementation of the Sparse Interaction Regularized Time-varying Gaussian Process (SIRTGP) model for EEG-based BCI classification, along with its non-interaction variant RTGP.

Both models support two link functions:
- **Probit**: z ~ N(μ, 1), p = Φ(z)
- **Logit**: p = sigmoid(μ), via Pólya-Gamma augmentation

---

## Workflow

### 1. Run MCMC

Submit SLURM array jobs (55 subjects × 3 chains = 165 tasks):

```bash
sbatch --account=<account> --partition=<partition> \
       submit_mcmc.sh sirtgp_probit /path/to/data /path/to/results
```

Or run a single chain directly:

```bash
python run_sirtgp_probit.py \
    --subject_id 1 --chain_id 0 \
    --data_dir /path/to/data \
    --out_dir  /path/to/results
```

Available models: `sirtgp_probit`, `rtgp_probit`, `sirtgp_logit`, `rtgp_logit`

### 2. Analyze Convergence and Accuracy

Compute Gelman-Rubin R-hat and posterior predictive accuracy for any burnin window:

```bash
sbatch --account=<account> --partition=<partition> \
       submit_analyze.sh sirtgp_probit \
       /path/to/results/real_sirtgp_xi1_6k_checkpoint \
       /path/to/data \
       results
```

Output: `results/burnin{B}_end{E}_s{id}_sirtgp_probit.csv`

### 3. Generate Result Files

Generate per-chain `.pickle` result files:

```bash
sbatch --account=<account> --partition=<partition> \
       submit_est_pickles.sh sirtgp \
       /path/to/data \
       /path/to/results \
       results/est_pickles
```

Available models: `sirtgp`, `rtgp`, `sirtgp_logit`, `rtgp_logit`

---

## Repository Structure

### Model

All core model implementations are located in the `model` folder.

- `SIRTGP_probit.py` – SIRTGP / RTGP with probit link
- `SIRTGP_logit.py` – SIRTGP / RTGP with logit link
- `helper.py` / `utils.py` – Supporting functions

### Run Scripts

- `run_sirtgp_probit.py` – Run one probit SIRTGP chain
- `run_rtgp_probit.py` – Run one probit RTGP chain
- `run_sirtgp_logit.py` – Run one logit SIRTGP chain
- `run_rtgp_logit.py` – Run one logit RTGP chain

### SLURM Scripts

- `submit_mcmc.sh` – Array job for MCMC (165 tasks)
- `submit_analyze.sh` – Array job for convergence diagnostics (1155 tasks)
- `submit_est_pickles.sh` – Array job for result file generation (55 tasks)

### Analysis Scripts

- `analyze_burnin_windows.py` – Gelman-Rubin R-hat and accuracy for any [burnin, end) window
- `make_est_pickles.py` – Generate per-chain posterior estimate files
- `strange_funcs.py` – EEG preprocessing and accuracy evaluation

### Data

The repository expects EEG data in `.mat` format, one file per subject:

```
/path/to/data/s01.mat
/path/to/data/s02.mat
...
/path/to/data/s55.mat
```

---

## Reproducibility

Each chain is seeded from `chain_id` (0, 1, or 2): Python, NumPy, PyTorch, and R seeds are all fixed at the start of each run. Posterior predictive accuracy uses `torch.manual_seed(burnin * 10000 + end)` for deterministic Bernoulli draws.

Total MCMC iterations: 6000. Recommended analysis windows: `burnin=0` (all samples) and `burnin=5000` (post-burnin, last 1000 samples).

---

## Python Environment

The code was tested using Python 3.9+.

Install dependencies with:

```bash
pip install -r requirements.txt
```
