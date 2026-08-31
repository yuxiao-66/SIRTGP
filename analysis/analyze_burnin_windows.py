"""
Compute Gelman-Rubin R-hat convergence diagnostics and posterior predictive
accuracy for a given [burnin, end) window, from MCMC checkpoint files.

Supports all four model variants via --model:
  sirtgp_probit | rtgp_probit | sirtgp_logit | rtgp_logit

Link functions
--------------
  Probit : z ~ N(mu, 1),  p = Phi(z),      y ~ Bernoulli(p)
  Logit  : p = sigmoid(mu),                 y ~ Bernoulli(p)

Convergence criterion
---------------------
  R-hat < 1.1 for w1 (and w2 for SIRTGP) and for log p(y|theta).

Usage (direct)
--------------
  python analyze_burnin_windows.py --model sirtgp_probit --burnin 5000 --ckpt_dir /path/to/checkpoints --data_dir /path/to/data

Usage (SLURM, see submit_analyze.sh)
-------------------------------------
  sbatch submit_analyze.sh sirtgp_probit

Output
------
  <out_dir>/burnin{burnin}_end{end}_s{sid}_{model}.csv
"""

import os, sys, glob, csv, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import strange_funcs, mat73
from model.utils import load_pickle

POLY, A, B  = 60, 0.01, 100
N_CHAINS    = 3
TOTAL_ITER  = 6000

MODEL_TAG = {
    "sirtgp_probit": "SIRTGP_probit",
    "rtgp_probit":   "RTGP",
    "sirtgp_logit":  "SIRTGP_logit",
    "rtgp_logit":    "RTGP_logit",
}


def rhat(chains):
    """Gelman-Rubin R-hat for a list of 1-D arrays (one per chain)."""
    M   = len(chains)
    n   = min(len(c) for c in chains)
    arr = np.stack([np.asarray(c[:n]) for c in chains])
    chain_means = arr.mean(axis=1)
    grand_mean  = arr.mean()
    B_          = n / (M - 1) * np.sum((chain_means - grand_mean) ** 2)
    W           = np.mean([np.var(arr[m], ddof=1) for m in range(M)])
    if W < 1e-12:
        return 1.0
    return float(np.sqrt(((n - 1) / n * W + B_ / n) / W))


def to_np(v):
    return v.numpy() if torch.is_tensor(v) else np.asarray(v)


def fisher_z(x):
    return np.arctanh(np.clip(x, -0.999999, 0.999999))


def load_test_data(subject_id, data_dir):
    """Load test EEG trials and pairwise correlation features for one subject."""
    EEG    = mat73.loadmat(os.path.join(data_dir, f"s{subject_id:02d}.mat"))
    X_test, y_test = strange_funcs.processRun2(EEG["test"])
    K, T   = X_test.shape[-2:]
    X_flat = X_test.reshape([-1, K, T])
    X0     = np.zeros((X_flat.shape[0], K * (K - 1) // 2))
    for i in range(X_flat.shape[0]):
        idx = 0
        for u in range(K - 1):
            for v in range(u + 1, K):
                X0[i, idx] = np.corrcoef(X_flat[i, u], X_flat[i, v])[0, 1]
                idx += 1
    X0 = fisher_z(X0)
    return (torch.from_numpy(X_flat).float(), torch.from_numpy(X0).float(),
            y_test, T * K, K * (K - 1) // 2)


def predict_score_window(mcmc, burnin, end, X_test, X0_test, ns1, ns2,
                         is_sirtgp, is_logit):
    """Posterior predictive probabilities for [burnin, end).
    Seed is fixed to (burnin * 10000 + end) for reproducibility.
    """
    torch.manual_seed(burnin * 10000 + end)
    S      = end - burnin
    test_n = X_test.shape[0]
    pred_U = torch.zeros(S, test_n)
    for i in range(S):
        idx         = burnin + i
        beta_thresh = mcmc["mcmc_beta"][idx] * mcmc["mcmc_thresh_beta"][idx]
        mu          = torch.einsum("tk,nkt->n", beta_thresh, X_test) / ns1
        if is_sirtgp:
            eta_thresh = mcmc["mcmc_eta"][idx] * mcmc["mcmc_thresh_eta"][idx]
            mu        += X0_test @ eta_thresh / ns2
        mu += mcmc["mcmc_beta0"][idx]
        if is_logit:
            p = torch.sigmoid(mu)
        else:
            z = torch.randn(test_n) + mu
            p = torch.special.ndtr(z)
        pred_U[i] = torch.bernoulli(p)
    return pred_U.mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",      required=True, choices=list(MODEL_TAG.keys()))
    p.add_argument("--burnin",     type=int, required=True)
    p.add_argument("--end",        type=int, default=TOTAL_ITER)
    p.add_argument("--subject_id", type=int, default=None,
                   help="Single subject (1-55); omit to run all found in ckpt_dir")
    p.add_argument("--ckpt_dir",   required=True,
                   help="Directory containing checkpoint .pickle files")
    p.add_argument("--data_dir",   required=True,
                   help="Directory containing s01.mat ... s55.mat")
    p.add_argument("--out_dir",    default="results")
    args = p.parse_args()

    is_sirtgp = args.model in ("sirtgp_probit", "sirtgp_logit")
    is_logit  = args.model in ("sirtgp_logit",  "rtgp_logit")
    burnin, end = args.burnin, args.end
    assert 0 <= burnin < end <= TOTAL_ITER
    model_str = MODEL_TAG[args.model]

    os.makedirs(args.out_dir, exist_ok=True)

    sid_str  = f"_s{args.subject_id:02d}" if args.subject_id is not None else ""
    out_path = os.path.join(args.out_dir,
                            f"burnin{burnin}_end{end}{sid_str}_{args.model}.csv")
    if os.path.exists(out_path):
        print(f"Already exists, skipping: {out_path}"); sys.exit(0)

    if args.subject_id is not None:
        subject_ids = [args.subject_id]
    else:
        files = sorted(glob.glob(os.path.join(args.ckpt_dir,
            f"s*_chain0_{model_str}_poly{POLY}_a{A}_b{B}_checkpoint.pickle")))
        subject_ids = sorted(set(int(os.path.basename(f)[1:3]) for f in files))
    assert len(subject_ids) > 0, "No checkpoint files found in ckpt_dir"
    print(f"[{args.model}] burnin={burnin} end={end} | subjects={subject_ids}\n")

    rows = []
    for sid in subject_ids:
        chain_ckpts, chain_ids = [], []
        for c in range(N_CHAINS):
            cp = os.path.join(args.ckpt_dir,
                f"s{sid:02d}_chain{c}_{model_str}_poly{POLY}_a{A}_b{B}_checkpoint.pickle")
            if os.path.exists(cp):
                chain_ckpts.append(load_pickle(cp))
                chain_ids.append(c)
        if len(chain_ckpts) < 2:
            continue

        mcmcs   = [ck["mcmc"]     for ck in chain_ckpts]
        logliks = [to_np(ck["loglik_y"]) for ck in chain_ckpts]
        X_test, X0_test, y_test, ns1, ns2 = load_test_data(sid, args.data_dir)

        w1_sl   = [to_np(m["mcmc_w1"])[burnin:end] for m in mcmcs]
        ll_sl   = [ll[burnin:end]                   for ll in logliks]
        rhat_w1 = rhat(w1_sl)
        rhat_ll = rhat(ll_sl)

        row = {
            "subject":          f"s{sid:02d}",
            "model":            args.model,
            "burnin":           burnin,
            "end":              end,
            "n_samples":        end - burnin,
            "n_chains":         len(chain_ckpts),
            "w1_rhat":          round(rhat_w1, 4),
            "w1_converged":     rhat_w1 < 1.1,
            "loglik_rhat":      round(rhat_ll, 4),
            "loglik_converged": rhat_ll < 1.1,
        }
        for c, m in zip(chain_ids, mcmcs):
            row[f"w1_postmean_chain{c}"] = round(
                float(to_np(m["mcmc_w1"])[burnin:end].mean()), 6)
        for c in range(N_CHAINS):
            row.setdefault(f"w1_postmean_chain{c}", float("nan"))

        if is_sirtgp:
            w2_sl   = [to_np(m["mcmc_w2"])[burnin:end] for m in mcmcs]
            rhat_w2 = rhat(w2_sl)
            row["w2_rhat"]      = round(rhat_w2, 4)
            row["w2_converged"] = rhat_w2 < 1.1
            for c, m in zip(chain_ids, mcmcs):
                row[f"w2_postmean_chain{c}"] = round(
                    float(to_np(m["mcmc_w2"])[burnin:end].mean()), 6)
            for c in range(N_CHAINS):
                row.setdefault(f"w2_postmean_chain{c}", float("nan"))

        chain_probs = []
        for c, m in zip(chain_ids, mcmcs):
            prob = predict_score_window(
                m, burnin, end, X_test, X0_test, ns1, ns2, is_sirtgp, is_logit)
            chain_probs.append(prob)
            acc = strange_funcs.evaluate_chr_accu(
                prob.reshape(-1, 15, 2, 6).numpy(), y_test)
            row[f"acc_chain{c}"] = round(float(acc[-1]), 4)
        for c in range(N_CHAINS):
            row.setdefault(f"acc_chain{c}", float("nan"))

        avg_prob = torch.stack(chain_probs).mean(0)
        acc_avg  = strange_funcs.evaluate_chr_accu(
            avg_prob.reshape(-1, 15, 2, 6).numpy(), y_test)
        row["acc_mean"] = round(float(acc_avg[-1]), 4)
        rows.append(row)

        w2_str = f"  w2_rhat={row.get('w2_rhat', 'N/A')}" if is_sirtgp else ""
        print(f"s{sid:02d}  w1_rhat={rhat_w1:.4f}{w2_str}  "
              f"ll_rhat={rhat_ll:.4f}  acc_mean={row['acc_mean']:.4f}")

    if not rows:
        print("No complete subjects found."); sys.exit(0)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
