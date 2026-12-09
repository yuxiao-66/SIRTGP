# Sparse Bayesian time-varying classification with signal interactions via relaxed-thresholded Gaussian process prior (SI-RTGP) for P300 BCI speller

## Overview

This repository contains the implementation of SI-RTGP and its non-interaction variant RTGP for EEG-based P300 BCI classification.

Both models support two link functions:
- **Probit**: z ~ N(mu, 1), p = Phi(z)
- **Logit**: p = sigmoid(mu), via Polya-Gamma augmentation

---

## Python Environment

The code was tested using Python 3.9+.

Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## Prepare Data

The repository expects EEG data in `.mat` format, one file per subject:

```
/path/to/data/s01.mat
/path/to/data/s02.mat
...
/path/to/data/s55.mat
```

---

## Workflow

### 1. Run MCMC

Submit SLURM array jobs (55 subjects x 3 chains = 165 tasks):

```bash
sbatch --account=<account> --partition=<partition> \
       slurm/submit_mcmc.sh sirtgp_probit /path/to/data /path/to/results
```

Or run a single chain directly:

```bash
python run/run_sirtgp_probit.py \
    --subject_id 1 --chain_id 0 \
    --data_dir /path/to/data \
    --out_dir  /path/to/results
```

Available models: `sirtgp_probit`, `rtgp_probit`, `sirtgp_logit`, `rtgp_logit`

Each run produces:
- A **checkpoint file** saved every 1000 iterations, allowing the job to resume if interrupted
- A **samples file** containing the full MCMC trace (6000 iterations), posterior means, and classification accuracy on the test set

### 2. Analyze Convergence and Accuracy

Compute Gelman-Rubin R-hat convergence diagnostics and posterior predictive classification accuracy for a specified [burnin, end) window across all subjects and chains:

```bash
sbatch --account=<account> --partition=<partition> \
       slurm/submit_analyze.sh sirtgp_probit \
       /path/to/results/real_sirtgp_xi1_6k_checkpoint \
       /path/to/data \
       results
```

Each output CSV (`results/burnin{B}_end{E}_s{id}_sirtgp_probit.csv`) contains per-subject rows with:
- R-hat for w1 (signal weight), w2 (interaction weight, SI-RTGP only), and log p(y|theta)
- Posterior mean of w1 and w2 for each chain
- Classification accuracy on the test set for each chain and the chain-averaged prediction

Convergence criterion: R-hat < 1.1 for all monitored quantities.

### 3. Generate Result Files

Generate per-chain `.pickle` result files:

```bash
sbatch --account=<account> --partition=<partition> \
       slurm/submit_est_pickles.sh sirtgp \
       /path/to/data \
       /path/to/results \
       results/est_pickles
```

Available models: `sirtgp`, `rtgp`, `sirtgp_logit`, `rtgp_logit`

Each output file (`s{id}_chain{c}_{MODEL}_burnin{B}_est.pickle`) contains:
- `post_est`: tuple of 12 posterior means -- beta, eta, beta_hat, eta_hat, threshold weights for beta and eta, w1, w2, sigma2_eta, sigma2_e, xisq, beta0
- `loglik`: full log-likelihood trace (6000 iterations)
- `method`: model name string
- `accu`: classification accuracy curve across the 15 stimulus sequences

### 4. Run Competing Methods

Fit the machine-learning baselines (LR, SVC, RF, XGBoost, EEGNet, SWLDA) for each subject (55 tasks):

```bash
pip install -r requirements-ml.txt

sbatch --account=<account> --partition=<partition> \
       slurm/submit_ml.sh /path/to/data /path/to/results
```

Or run a single subject directly:

```bash
python run/run_ml.py --subject_id 1 \
    --data_dir /path/to/data \
    --out_dir  /path/to/results
```

Use `--methods` to run a subset, e.g. `--methods LR SWLDA`. Each output file (`real_ml/s{id}_{method}.pickle`) contains the classification accuracy curve across the 15 stimulus sequences. SVC is a linear SVM fitted with stochastic gradient descent (`SGDClassifier`, hinge loss); see `run/run_ml.py` for all hyperparameters.

### 5. Compute Accuracy Curves

Compute the character accuracy after 1-15 stimulus sequences for each subject and chain, from the MCMC checkpoints, for two posterior windows: all 6000 iterations (`burnin=0`) and the last 1000 (`burnin=5000`):

```bash
sbatch --account=<account> --partition=<partition> \
       slurm/submit_accu_curves.sh sirtgp /path/to/data /path/to/results
```

Available models: `sirtgp`, `rtgp`, `sirtgp_logit`, `rtgp_logit`

**Precomputed output is included** in `output/real/accu_curves/` (55 subjects x 4 models), so tables and figures can be reproduced without rerunning the MCMC. Each file `s{id}_{model}_accu_curve.csv` has one row per window and chain, with columns `subject, model, burnin, end, source, seq_1, ..., seq_15`.

---

## Simulation Study

Simulated P300 speller data follow the design in the Supplement: R = 19 characters ("THE_QUICK_BROWN_FOX" on a 6 x 6 speller), S = 5 sequences of J = 12 flashes, K = 6 channels and T = 40 time points, for both training and test sets. Each flash is

```
X = alpha_target/nontarget + sqrt(sigma_2) * white noise + sqrt(tau_2) * channel-correlated noise
```

with correlation matrix `Sigma1` for target flashes and `Sigma0` otherwise (`model/helper.py`). Channels 1-4 carry signal, and the peak ratio alpha is the ratio of target to nontarget peak height on those channels. Each setting has 50 replicates. The paper varies one factor at a time around the baseline alpha = 2.5, sigma_2 = 20, tau_2 = 9:

| alpha | sigma_2 | tau_2 |
|---|---|---|
| 2.5, 3.0, 3.5 | 20 | 9 |
| 2.5 | 20, 25, 40 | 9 |
| 2.5 | 20 | 1, 4, 9 |

All commands are run from the repository root. By default, data are written to `data/sim/` and results to `results/sim/`. GP basis: `poly=10, a=0.01, b=50`; MCMC: 8000 burn-in iterations and 2000 samples.

### 1. Generate Data

```bash
python simulation/gen_sim_data.py 19 5 <alpha> <sigma_2> <tau_2> --n_sim 50
```

### 2. Fit Methods

```bash
python simulation/run_sim_rtgp.py 2.5 20 9 --method SIRTGP_probit --process 10
python simulation/run_sim_stgp.py 2.5 20 9 --method SSTGP         --process 10
python simulation/run_sim_ml.py   2.5 20 9                          --process 10
```

- `run_sim_rtgp.py`: `SIRTGP_probit`, `SIRTGP_logit` (SI-RTGP) and `SRTGP_probit`, `SRTGP_logit` (RTGP, no interaction term)
- `run_sim_stgp.py`: `SSTGP` (STGP-P in the paper) and `SISTGP`
- `run_sim_ml.py`: LR, SVC, RF, XGBoost, EEGNet and SWLDA; requires `pip install -r requirements-ml.txt`

Replicates run in parallel with `--process` worker processes. Each run saves `results/sim/sim_pr_{alpha}_sig2_{sigma_2}_tau2_{tau_2}_{method}.pickle` and appends a summary row to `results/sim/sim_accuracy.csv`.

Or submit with SLURM (from the repository root):

```bash
sbatch --account=<account> --partition=<partition> slurm/submit_sim_data.sh 2.5 20 9
sbatch --account=<account> --partition=<partition> slurm/submit_sim.sh SIRTGP_probit 2.5 20 9
```

`slurm/submit_sim.sh` accepts any method above, or `ML` for all machine-learning baselines.

### 3. Summarize

```bash
python simulation/summarize_sim.py --selection 2.5 20 9
```

- **Prediction accuracy**: character-level accuracy using the first 1-5 sequences; Mean and SD are computed over the 50 replicates and sequences 1-5. Accuracy using all 5 sequences is also reported.
- **Selection accuracy**: ESWR and EEWR per channel for SI-RTGP (non-zero median-probability-model estimate of beta, i.e. posterior inclusion probability > 0.5) and SWLDA (non-zero weight).

---

## Repository Structure

```
model/
    SIRTGP_probit.py       SI-RTGP and RTGP with probit link
    SIRTGP_logit.py        SI-RTGP and RTGP with logit link
    helper.py / utils.py   Supporting functions
    STGP_probit.py         STGP baseline (simulation)
    swlda.py / stepwise.py SWLDA baseline
    EEGModels.py           EEGNet baseline

run/
    run_sirtgp_probit.py   Run one SI-RTGP probit chain
    run_rtgp_probit.py     Run one RTGP probit chain
    run_sirtgp_logit.py    Run one SI-RTGP logit chain
    run_rtgp_logit.py      Run one RTGP logit chain
    run_ml.py              Run the machine-learning baselines for one subject

analysis/
    analyze_burnin_windows.py   Convergence diagnostics and accuracy for any [burnin, end) window
    make_est_pickles.py         Generate per-chain posterior estimate files
    compute_accu_curves.py      Per-chain accuracy curves over 15 sequences

slurm/
    submit_mcmc.sh             Array job for MCMC (55 subjects x 3 chains = 165 tasks)
    submit_analyze.sh          Array job for convergence diagnostics (21 windows x 55 subjects = 1155 tasks)
    submit_est_pickles.sh      Array job for result file generation (55 tasks)
    submit_ml.sh               Array job for the machine-learning baselines (55 tasks)
    submit_accu_curves.sh      Array job for accuracy curves (55 tasks)
    submit_sim_data.sh         Generate simulated data for one setting
    submit_sim.sh              Fit one method to one simulation setting

simulation/
    sim_data.py                Data-generating model
    gen_sim_data.py            Generate train/test replicates for one setting
    run_sim_rtgp.py            SI-RTGP and RTGP (probit and logit)
    run_sim_stgp.py            STGP baselines
    run_sim_ml.py              Machine-learning baselines
    summarize_sim.py           Prediction and selection accuracy tables

strange_funcs.py       EEG preprocessing and accuracy evaluation
data/                  GP basis files for the simulations (EEG data not included)
output/real/accu_curves/   Precomputed real-data accuracy curves (SI-RTGP and RTGP, probit and logit)
```

---

## Reproducibility

Each chain is seeded from `chain_id` (0, 1, or 2): Python, NumPy, PyTorch, and R seeds are all fixed at the start of each run.

Total MCMC iterations: 6000. Recommended analysis windows: `burnin=0` (all samples) and `burnin=5000` (post-burnin, last 1000 samples).
