"""
Generate per-chain est.pickle files matching the format of
s01_SIRTGP_logit_poly60_a0.01_b100_xi1_est.pickle.

Content:
  post_est : tuple of 12 posterior means (same order as model.post_means())
  loglik   : full loglik_y tensor (6000,)
  method   : model name string
  accu     : shape (15,) accuracy curve

Probit: burnin=0 and burnin=5000
Logit:  burnin=0 only

Output: results/est_pickles/s{id}_chain{c}_{MODEL}_poly60_a0.01_b100_xi1_burnin{burnin}_est.pickle

SLURM: SLURM_ARRAY_TASK_ID = 1..55
"""

import os, sys, pickle, argparse
import numpy as np
import torch
import mat73

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import strange_funcs
from model.utils import load_pickle

POLY, A, B = 60, 0.01, 100
TOTAL_ITER = 6000
N_SEQ      = 15

# Checkpoint subdirectory name inside --ckpt_base_dir for each model
CKPT_SUBDIR = {
    "sirtgp":       "real_sirtgp_xi1_6k_checkpoint",
    "rtgp":         "real_rtgp_xi1_6k_checkpoint",
    "sirtgp_logit": "real_sirtgp_logit_xi1_6k_checkpoint",
    "rtgp_logit":   "real_rtgp_logit_xi1_6k_checkpoint",
}
MODEL_TAG = {
    "sirtgp":       "SIRTGP_probit",
    "rtgp":         "RTGP_probit",
    "sirtgp_logit": "SIRTGP_logit",
    "rtgp_logit":   "RTGP_logit",
}
# Checkpoint filenames use a different tag for RTGP (no "_probit" suffix)
CKPT_TAG = {
    "sirtgp":       "SIRTGP_probit",
    "rtgp":         "RTGP",
    "sirtgp_logit": "SIRTGP_logit",
    "rtgp_logit":   "RTGP_logit",
}
WINDOWS = {
    "sirtgp":       [0, 5000],
    "rtgp":         [0, 5000],
    "sirtgp_logit": [0],
    "rtgp_logit":   [0],
}

def to_np(v):
    return v.numpy() if torch.is_tensor(v) else np.asarray(v)

def fisher_z(x):
    return np.arctanh(np.clip(x, -0.999999, 0.999999))

def load_test_data(sid, data_dir):
    EEG = mat73.loadmat(os.path.join(data_dir, f"s{sid:02d}.mat"))
    X_test, y_test = strange_funcs.processRun2(EEG["test"])
    K, T = X_test.shape[-2:]
    X_flat = X_test.reshape([-1, K, T])
    V0 = K * (K - 1) // 2
    X0 = np.zeros((X_flat.shape[0], V0))
    for i in range(X_flat.shape[0]):
        idx = 0
        for u in range(K - 1):
            for v in range(u + 1, K):
                X0[i, idx] = np.corrcoef(X_flat[i, u], X_flat[i, v])[0, 1]
                idx += 1
    X0 = fisher_z(X0)
    return (torch.from_numpy(X_flat).float(),
            torch.from_numpy(X0).float(),
            y_test, T * K, K * (K - 1) // 2)

def predict_window(mcmc, burnin, end, X_test, X0_test, ns1, ns2, is_sirtgp, is_logit):
    torch.manual_seed(burnin * 10000 + end)
    S = end - burnin
    pred_U = torch.zeros(S, X_test.shape[0])
    for i in range(S):
        idx = burnin + i
        beta_thresh = mcmc["mcmc_beta"][idx] * mcmc["mcmc_thresh_beta"][idx]
        mu = torch.einsum("tk,nkt->n", beta_thresh, X_test) / ns1
        if is_sirtgp:
            eta_thresh = mcmc["mcmc_eta"][idx] * mcmc["mcmc_thresh_eta"][idx]
            mu += X0_test @ eta_thresh / ns2
        mu += mcmc["mcmc_beta0"][idx]
        if is_logit:
            p = torch.sigmoid(mu)
        else:
            z = torch.randn(X_test.shape[0]) + mu
            p = torch.special.ndtr(z)
        pred_U[i] = torch.bernoulli(p)
    return pred_U.mean(0)

def compute_post_est(mcmc, burnin, end):
    """Compute posterior means over [burnin, end), matching model.post_means() output.
    Order: beta, eta, beta_hat, eta_hat, thresh_beta, thresh_eta,
           w1, w2, sigma2_eta, sigma2_e, xisq, beta0
    (RTGP stores eta fields too, just not updated during fit_s)
    """
    sl = slice(burnin, end)
    return (
        mcmc["mcmc_beta"][sl].mean(0),
        mcmc["mcmc_eta"][sl].mean(0),
        mcmc["mcmc_beta_hat"][sl].mean(0),
        mcmc["mcmc_eta_hat"][sl].mean(0),
        mcmc["mcmc_thresh_beta"][sl].mean(0),
        mcmc["mcmc_thresh_eta"][sl].mean(0),
        mcmc["mcmc_w1"][sl].mean(),
        mcmc["mcmc_w2"][sl].mean(),
        mcmc["mcmc_sigma2_eta"][sl].mean(),
        mcmc["mcmc_sigma2_e"][sl].mean(),
        mcmc["mcmc_xisq"][sl].mean(),
        mcmc["mcmc_beta0"][sl].mean(),
    )

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",         required=True, choices=list(CKPT_SUBDIR.keys()))
    p.add_argument("--data_dir",      required=True,
                   help="Directory containing s01.mat ... s55.mat")
    p.add_argument("--ckpt_base_dir", required=True,
                   help="Base directory that contains the model checkpoint subdirectories")
    p.add_argument("--subject_id",    type=int, default=None)
    p.add_argument("--out_dir",       default="results/est_pickles")
    args = p.parse_args()

    if args.subject_id is None:
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        args.subject_id = int(task) if task else None
    if args.subject_id is None:
        print("Need --subject_id or SLURM_ARRAY_TASK_ID"); sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    sid       = args.subject_id
    is_sirtgp = args.model in ("sirtgp", "sirtgp_logit")
    is_logit  = args.model in ("sirtgp_logit", "rtgp_logit")
    ckpt_dir  = os.path.join(args.ckpt_base_dir, CKPT_SUBDIR[args.model])
    model_str = MODEL_TAG[args.model]   # used in output filenames
    ckpt_tag  = CKPT_TAG[args.model]    # used in checkpoint filenames
    burnins   = WINDOWS[args.model]

    X_test, X0_test, y_test, ns1, ns2 = load_test_data(sid, args.data_dir)
    n_trials = y_test.shape[0]

    for c in range(3):
        cp = os.path.join(ckpt_dir,
            f"s{sid:02d}_chain{c}_{ckpt_tag}_poly{POLY}_a{A}_b{B}_checkpoint.pickle")
        if not os.path.exists(cp):
            print(f"  Missing chain{c}, skip"); continue
        ck = load_pickle(cp)
        mcmc    = ck["mcmc"]
        loglik_y = ck["loglik_y"]  # full (6000,) tensor

        for burnin in burnins:
            out_name = (f"s{sid:02d}_chain{c}_{model_str}"
                        f"_poly{POLY}_a{A}_b{B}_xi1_burnin{burnin}_est.pickle")
            out_path = os.path.join(args.out_dir, out_name)
            if os.path.exists(out_path):
                print(f"  Skip {out_name}"); continue

            end = TOTAL_ITER
            post_est = compute_post_est(mcmc, burnin, end)

            prob = predict_window(mcmc, burnin, end,
                                  X_test, X0_test, ns1, ns2, is_sirtgp, is_logit)
            accu = strange_funcs.evaluate_chr_accu(
                prob.reshape(n_trials, N_SEQ, 2, 6).numpy(), y_test
            )

            result = {
                "post_est": post_est,
                "loglik":   loglik_y,
                "method":   model_str,
                "accu":     accu,
            }

            with open(out_path, "wb") as fh:
                pickle.dump(result, fh)
            print(f"  Saved {out_name}  accu@15={accu[-1]:.4f}")

if __name__ == "__main__":
    main()
