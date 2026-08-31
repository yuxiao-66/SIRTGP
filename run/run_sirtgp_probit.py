"""
Run SIRTGP (probit link) MCMC chains on real EEG data.

Configuration:
  - xisq = 1 (fixed, not updated)
  - first_burnin = 0, second_burnin = 0
  - mcmc_sample = 6000 (all iterations stored in checkpoint)
  - Seed = chain_id (0/1/2) for reproducibility across Python, NumPy, PyTorch, and R

Usage (typically submitted via submit_sirtgp_probit.sh):
  python run_sirtgp_probit.py --subject_id 1 --chain_id 0

Output:
  Checkpoint: <RESULTS_DIR>/real_sirtgp_probit_checkpoint/<tag>_checkpoint.pickle
  Samples:    <RESULTS_DIR>/real_sirtgp_probit_samples/<tag>_samples.pickle
"""

import os, sys, argparse, random
import numpy as np
import torch
import rpy2.robjects as ro
import mat73

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import strange_funcs
import model.SIRTGP_probit as sirtgp_probit
from model.utils import save_pickle, load_pickle


FIRST_BURNIN  = 0
SECOND_BURNIN = 0
MCMC_SAMPLE   = 6000
BURNIN_CUTOFF = 5000  # analysis window: iterations [5000, 6000)


def set_seed(seed):
    """Fix all random seeds (Python, NumPy, PyTorch, R) for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ro.r('set.seed({})'.format(seed))


def fisher_z(x):
    x = np.clip(x, -0.999999, 0.999999)
    return 0.5 * np.log((1 + x) / (1 - x))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   required=True, help="Directory containing s01.mat ... s55.mat")
    p.add_argument("--out_dir",    required=True, help="Directory to store checkpoints and samples")
    p.add_argument("--subject_id", type=int, default=1)
    p.add_argument("--chain_id",   type=int, default=0)
    p.add_argument("--poly",       type=int,   default=60)
    p.add_argument("--a",          type=float, default=0.01)
    p.add_argument("--b",          type=int,   default=100)
    return p.parse_args()


def load_data(subject_id, data_dir):
    """Load EEG data for one subject, returning train/test tensors and Fisher-z pairwise correlations."""
    file_path = os.path.join(data_dir, f"s{subject_id:02d}.mat")
    EEG = mat73.loadmat(file_path)
    X_train, y_train = strange_funcs.processRun2(EEG["train"])
    X_test,  y_test  = strange_funcs.processRun2(EEG["test"])
    K, T = X_train.shape[-2:]
    V0   = K * (K - 1) // 2
    X_train = X_train.reshape([-1, K, T])
    X_test  = X_test.reshape( [-1, K, T])
    y_train = y_train.reshape(-1)
    N_train, N_test = X_train.shape[0], X_test.shape[0]
    X0_train = np.zeros((N_train, V0))
    X0_test  = np.zeros((N_test,  V0))
    for i in range(N_train):
        idx = 0
        for u in range(K - 1):
            for v in range(u + 1, K):
                X0_train[i, idx] = np.corrcoef(X_train[i, u], X_train[i, v])[0, 1]
                idx += 1
    for i in range(N_test):
        idx = 0
        for u in range(K - 1):
            for v in range(u + 1, K):
                X0_test[i, idx] = np.corrcoef(X_test[i, u], X_test[i, v])[0, 1]
                idx += 1
    X0_train = fisher_z(X0_train)
    X0_test  = fisher_z(X0_test)
    return (torch.from_numpy(X_train).float(), torch.from_numpy(X0_train).float(),
            torch.from_numpy(y_train).float(), torch.from_numpy(X_test).float(),
            torch.from_numpy(X0_test).float(), y_test)


def main():
    args = get_args()
    set_seed(args.chain_id)

    ckpt_dir = os.path.join(args.out_dir, "real_sirtgp_xi1_6k_checkpoint")
    os.makedirs(ckpt_dir, exist_ok=True)
    tag        = f"s{args.subject_id:02d}_chain{args.chain_id}_SIRTGP_probit_poly{args.poly}_a{args.a}_b{args.b}"
    ckpt_path  = os.path.join(ckpt_dir, f"{tag}_checkpoint.pickle")
    out_dir    = os.path.join(args.out_dir, "real_sirtgp_xi1_6k_samples")
    os.makedirs(out_dir, exist_ok=True)
    out_path   = os.path.join(out_dir, f"{tag}_samples.pickle")
    state_path = os.path.join(args.out_dir, f"{tag}_state.pickle")

    if os.path.exists(out_path):
        print(f"Already exists, skipping: {out_path}")
        sys.exit(0)

    # Resume from checkpoint if one exists, otherwise start fresh
    start_iter  = 0
    init_kwargs = {"xisq": torch.ones(1)}
    ckpt        = None

    if os.path.exists(ckpt_path):
        ckpt = load_pickle(ckpt_path)
        start_iter = ckpt['completed_iter']
        s = ckpt['state']
        init_kwargs = {
            "init_e":          s["e"],
            "init_beta_hat":   s["beta_hat"],
            "init_eta":        s["eta"],
            "init_eta_hat":    s["eta_hat"],
            "init_w1":         s["w1"],
            "init_w2":         s["w2"],
            "init_sigma2_eta": s["sigma2_eta"],
            "init_beta0":      s["beta0"],
            "init_z":          s["z"],
            "xisq":            torch.ones(1),
        }
        print(f"Resuming from checkpoint at iter {start_iter}")
    else:
        print("Starting fresh")

    X_train, X0_train, y_train, X_test, X0_test, y_test = load_data(args.subject_id, args.data_dir)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    model = sirtgp_probit.SIRTGP_probit(
        y_train, X_train, X0_train,
        poly_degree=args.poly, a=args.a, b=args.b,
        first_burnin=FIRST_BURNIN,
        second_burnin=SECOND_BURNIN,
        thin=1,
        mcmc_sample=MCMC_SAMPLE,
        **init_kwargs,
    )

    if ckpt is not None:
        for attr, val in ckpt['mcmc'].items():
            setattr(model, attr, val)
        model.loglik_y = ckpt['loglik_y']

    # Checkpoint saved every 1000 iterations to allow resuming
    model.fit_si(mute=False, start_iter=start_iter,
                 checkpoint_every=1000, checkpoint_path=ckpt_path)

    state = {
        "e": model.e, "beta": model.beta, "beta_hat": model.beta_hat,
        "eta": model.eta, "eta_hat": model.eta_hat,
        "w1": model.w1, "w2": model.w2,
        "sigma2_eta": model.sigma2_eta, "beta0": model.beta0,
        "xisq": model.xisq, "z": model.z,
        "subject_id": args.subject_id, "chain_id": args.chain_id,
    }
    save_pickle(state, state_path)

    # Prediction using the last (MCMC_SAMPLE - BURNIN_CUTOFF) samples
    post_res  = model.post_means()
    post_pred = model.predict_score(X_test, X0_test)
    ypred     = post_pred.reshape(-1, 15, 2, 6)
    my_accu   = strange_funcs.evaluate_chr_accu(ypred.numpy(), y_test)

    samples = {
        "mcmc_w1":         model.mcmc_w1,           # full 6000-iter trace
        "mcmc_w2":         model.mcmc_w2,
        "mcmc_sigma2_eta": model.mcmc_sigma2_eta,
        "mcmc_beta0":      model.mcmc_beta0,
        "loglik_all":      model.loglik_y,           # full 6000-iter log-likelihood
        "loglik_samples":  model.loglik_y[BURNIN_CUTOFF:],  # post-burnin window
        "post_est":        post_res,
        "accu":            my_accu,
        "subject_id":      args.subject_id,
        "chain_id":        args.chain_id,
        "burnin_cutoff":   BURNIN_CUTOFF,
        "iter_range":      f"1-{MCMC_SAMPLE}",
    }
    save_pickle(samples, out_path)

    print(f"\nAccuracy (15 reps): {[round(float(x), 3) for x in my_accu]}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
