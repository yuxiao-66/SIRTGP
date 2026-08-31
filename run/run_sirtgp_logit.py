"""
Run one SIRTGP-logit chain for a single subject.

Configuration
-------------
- Link function : logit (Pólya-Gamma augmentation)
- xisq          : fixed at 1 (first_burnin=0, second_burnin=0, so xisq is never annealed)
- Iterations    : 6000 total; first 5000 treated as burn-in during analysis
- Output        : checkpoint every 1000 iters + final samples pickle

Seed policy
-----------
Seeds Python / NumPy / PyTorch / R once at the start of a fresh run using chain_id
(0, 1, or 2).  On resume from checkpoint, R's .Random.seed is restored from the
checkpoint so that PG and truncated-Normal draws continue from exactly where they
left off (no discontinuity in the MCMC trace).

Usage (typically submitted via submit_sirtgp_logit.sh)
------------------------------------------------------
  python run_sirtgp_logit.py --subject_id 1 --chain_id 0
"""

import os, sys, argparse, random
import numpy as np
import torch
import rpy2.robjects as ro
import mat73

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import strange_funcs
import model.SIRTGP_logit as sirtgp_logit
from model.utils import save_pickle, load_pickle


FIRST_BURNIN  = 0
SECOND_BURNIN = 0    # xisq is fixed (no annealing)
MCMC_SAMPLE   = 6000
BURNIN_CUTOFF = 5000 # analysis uses iterations [5000, 6000)


def set_seed(seed):
    """Fix Python / NumPy / PyTorch / R random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ro.r('set.seed({})'.format(seed))


def fisher_z(x):
    """Fisher z-transform for correlation features (stabilizes variance)."""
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
    """Load EEG data for one subject, compute pairwise-correlation interaction features."""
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
    for arr, X0 in [(X_train, X0_train), (X_test, X0_test)]:
        for i in range(arr.shape[0]):
            idx = 0
            for u in range(K - 1):
                for v in range(u + 1, K):
                    X0[i, idx] = np.corrcoef(arr[i, u], arr[i, v])[0, 1]
                    idx += 1
    X0_train = fisher_z(X0_train)
    X0_test  = fisher_z(X0_test)

    return (torch.from_numpy(X_train).float(), torch.from_numpy(X0_train).float(),
            torch.from_numpy(y_train).float(), torch.from_numpy(X_test).float(),
            torch.from_numpy(X0_test).float(), y_test)


def main():
    args = get_args()

    ckpt_dir   = os.path.join(args.out_dir, "real_sirtgp_logit_xi1_6k_checkpoint")
    out_dir    = os.path.join(args.out_dir, "real_sirtgp_logit_xi1_6k_samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir,  exist_ok=True)

    tag        = (f"s{args.subject_id:02d}_chain{args.chain_id}_SIRTGP_logit"
                  f"_poly{args.poly}_a{args.a}_b{args.b}")
    ckpt_path  = os.path.join(ckpt_dir, f"{tag}_checkpoint.pickle")
    out_path   = os.path.join(out_dir,  f"{tag}_samples.pickle")
    state_path = os.path.join(args.out_dir, f"{tag}_state.pickle")

    if os.path.exists(out_path):
        print(f"Already exists, skipping: {out_path}")
        sys.exit(0)

    start_iter      = 0
    init_kwargs     = {"xisq": torch.ones(1)}
    ckpt            = None
    sigma2_e_resume = None

    if os.path.exists(ckpt_path):
        # Resume from checkpoint: restore all model parameters and R's RNG state.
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
            "init_omega":      s["omega"],
            "xisq":            torch.ones(1),
        }
        sigma2_e_resume = s.get("sigma2_e", None)
        print(f"Resuming from checkpoint at iter {start_iter}")
    else:
        # Fresh start: fix all random seeds now.
        set_seed(args.chain_id)
        print("Starting fresh")

    X_train, X0_train, y_train, X_test, X0_test, y_test = load_data(args.subject_id, args.data_dir)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    model = sirtgp_logit.SIRTGP_logit(
        y_train, X_train, X0_train,
        poly_degree=args.poly, a=args.a, b=args.b,
        first_burnin=FIRST_BURNIN,
        second_burnin=SECOND_BURNIN,
        thin=1,
        mcmc_sample=MCMC_SAMPLE,
        **init_kwargs,
    )

    if ckpt is not None:
        # Restore MCMC sample arrays and log-likelihood trace from checkpoint.
        for attr, val in ckpt['mcmc'].items():
            setattr(model, attr, val)
        model.loglik_y = ckpt['loglik_y']
        if sigma2_e_resume is not None:
            model.sigma2_e = float(sigma2_e_resume)
        # Restore R's RNG so PG / truncated-Normal draws continue organically.
        if 'r_random_seed' in ckpt:
            seed_vec = ', '.join(str(int(x)) for x in ckpt['r_random_seed'])
            ro.r(f'.Random.seed <- as.integer(c({seed_vec}))')

    model.fit_si(mute=False, start_iter=start_iter,
                 checkpoint_every=1000, checkpoint_path=ckpt_path)

    # Save final sampler state (useful for diagnostics / restarts).
    state = {
        "e": model.e, "beta": model.beta, "beta_hat": model.beta_hat,
        "eta": model.eta, "eta_hat": model.eta_hat,
        "w1": model.w1, "w2": model.w2,
        "sigma2_eta": model.sigma2_eta, "beta0": model.beta0,
        "xisq": model.xisq, "omega": model.omega,
        "subject_id": args.subject_id, "chain_id": args.chain_id,
    }
    save_pickle(state, state_path)

    post_res  = model.post_means()
    post_pred = model.predict_score(X_test, X0_test)
    ypred     = post_pred.reshape(-1, 15, 2, 6)
    my_accu   = strange_funcs.evaluate_chr_accu(ypred.numpy(), y_test)

    samples = {
        "mcmc_w1":         model.mcmc_w1,
        "mcmc_w2":         model.mcmc_w2,
        "mcmc_sigma2_eta": model.mcmc_sigma2_eta,
        "mcmc_beta0":      model.mcmc_beta0,
        "loglik_all":      model.loglik_y,
        "loglik_samples":  model.loglik_y[BURNIN_CUTOFF:],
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
