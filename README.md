# SIRTGP / RTGP

Sparse Interaction Regularized Time-varying Gaussian Process (SIRTGP) and its non-interaction variant RTGP for EEG-based BCI classification.

Both models share the same codebase. RTGP is SIRTGP with the interaction weight fixed at zero (`w2 = 0`, `eta = 0`), so `fit_s()` is used in place of `fit_si()`.

---

## Repository structure

```
model/
  SIRTGP_probit.py      # probit link (z ~ N(mu,1), p = Phi(z))
  SIRTGP_logit.py       # logit link  (p = sigmoid(mu), Pólya-Gamma augmentation)
  helper.py / utils.py  # shared utilities

run_sirtgp_probit.py    # run one probit SIRTGP chain
run_rtgp_probit.py      # run one probit RTGP chain
run_sirtgp_logit.py     # run one logit SIRTGP chain
run_rtgp_logit.py       # run one logit RTGP chain

submit_mcmc.sh          # SLURM array job: 55 subjects × 3 chains = 165 tasks
submit_analyze.sh       # SLURM array job: convergence diagnostics + accuracy
submit_est_pickles.sh   # SLURM array job: generate per-chain est.pickle files

analyze_burnin_windows.py   # compute Gelman-Rubin R-hat and accuracy for any [burnin, end)
make_est_pickles.py         # generate compact per-chain result files

strange_funcs.py        # EEG preprocessing and accuracy evaluation
data/                   # EEG .mat files (s01.mat ... s55.mat) — not included
```

---

## Quick start (single subject, no SLURM)

```bash
pip install -r requirements.txt

python run_sirtgp_probit.py \
    --subject_id 1 --chain_id 0 \
    --data_dir /path/to/data \
    --out_dir  /path/to/results
```

Each run script produces:
- `<out_dir>/real_<model>_xi1_6k_checkpoint/<tag>_checkpoint.pickle` — resumable checkpoint (saved every 1000 iterations)
- `<out_dir>/real_<model>_xi1_6k_samples/<tag>_samples.pickle` — final samples and accuracy

---

## SLURM array jobs

Pass `--account` and `--partition` directly to `sbatch`. The scripts accept all required paths as positional arguments so no file editing is needed.

### Run MCMC (165 tasks: 55 subjects × 3 chains)

```bash
sbatch --account=<account> --partition=<partition> \
       submit_mcmc.sh sirtgp_probit /path/to/data /path/to/results
```

Supported models: `sirtgp_probit`, `rtgp_probit`, `sirtgp_logit`, `rtgp_logit`

### Convergence diagnostics and accuracy (1155 tasks: 21 windows × 55 subjects)

```bash
sbatch --account=<account> --partition=<partition> \
       submit_analyze.sh sirtgp_probit \
       /path/to/results/real_sirtgp_xi1_6k_checkpoint \
       /path/to/data \
       results
```

Output: `results/burnin{B}_end{E}_s{id}_sirtgp_probit.csv` per subject and window.

### Generate est.pickle files (55 tasks)

```bash
sbatch --account=<account> --partition=<partition> \
       submit_est_pickles.sh sirtgp \
       /path/to/data \
       /path/to/results \
       results/est_pickles
```

Supported models: `sirtgp`, `rtgp`, `sirtgp_logit`, `rtgp_logit`

Output: one `.pickle` per chain per burnin window, containing posterior means, log-likelihood trace, and accuracy curve.

---

## Reproducibility

- Each chain is seeded from `chain_id` (0, 1, or 2): Python, NumPy, PyTorch, and R seeds are all fixed.
- Accuracy predictions use `torch.manual_seed(burnin * 10000 + end)` for deterministic Bernoulli draws.
- Total MCMC iterations: 6000. Analysis windows: `burnin=0` (all samples) and `burnin=5000` (post-burnin, last 1000).

---

## Python environment

Tested with Python 3.9+.

```bash
pip install -r requirements.txt
```
