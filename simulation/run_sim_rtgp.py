"""
Fit SIRTGP / SRTGP (probit or logit) to every replicate of one simulation setting.

Methods:
  SIRTGP_probit, SIRTGP_logit : with channel-interaction term (fit_si)
  SRTGP_probit,  SRTGP_logit  : without interaction term     (fit_s)

Usage (from anywhere):
    python simulation/run_sim_rtgp.py 3.0 20 9 --method SIRTGP_probit --n_sim 50 --process 10

Input:  <data_dir>/sim_pr_{pr}_sig2_{sigma_2}_tau2_{tau_2}.pickle   (from gen_sim_data.py)
Output: <out_dir>/sim_pr_{pr}_sig2_{sigma_2}_tau2_{tau_2}_{method}.pickle
            list of {'accuracy', 'logll', 'post_res'}, one per replicate
        <out_dir>/sim_accuracy.csv   (appends: setting, method, mean and sd accuracy by sequence)
"""

import os, sys, argparse, csv, random
import multiprocessing as mp
from functools import partial

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
import rpy2.robjects as ro

import strange_funcs
import model.helper as hp
import model.SIRTGP_probit as sirtgp_probit
import model.SIRTGP_logit as sirtgp_logit
from model.utils import save_pickle, load_pickle

S = 5
K, T = hp.beta.shape[0], hp.beta.shape[2]
METHODS = ["SIRTGP_probit", "SRTGP_probit", "SIRTGP_logit", "SRTGP_logit"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ro.r("set.seed({})".format(seed))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("peak_ratio", type=float)
    p.add_argument("sigma_2", type=int)
    p.add_argument("tau_2", type=int)
    p.add_argument("--method", choices=METHODS, default="SIRTGP_probit")
    p.add_argument("--n_sim", type=int, default=50)
    p.add_argument("--process", type=int, default=1, help="parallel worker processes")
    p.add_argument("--poly", type=int, default=10)
    p.add_argument("--a", type=float, default=0.01)
    p.add_argument("--b", type=int, default=50)
    p.add_argument("--first_burnin", type=int, default=8000)
    p.add_argument("--second_burnin", type=int, default=0)
    p.add_argument("--mcmc_sample", type=int, default=2000)
    p.add_argument("--thin", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_dir", default=os.path.join(REPO, "data", "sim"))
    p.add_argument("--out_dir", default=os.path.join(REPO, "results", "sim"))
    return p.parse_args()


def fit(i, sim_data, args):
    set_seed(args.seed)
    data = sim_data[i]
    X_train  = torch.from_numpy(data["X_train"].reshape([-1, K, T])).float()
    X0_train = torch.from_numpy(data["X0_train"]).float()
    y_train  = torch.from_numpy(data["Y_train"]).float()
    X_test   = torch.from_numpy(data["X_test"].reshape([-1, K, T])).float()
    X0_test  = torch.from_numpy(data["X0_test"]).float()
    y_test   = data["Y_test"].reshape(-1, S, 2, 6)

    cls = sirtgp_probit.SIRTGP_probit if args.method.endswith("probit") else sirtgp_logit.SIRTGP_logit
    model = cls(y_train, X_train, X0_train,
                poly_degree=args.poly, a=args.a, b=args.b,
                first_burnin=args.first_burnin, second_burnin=args.second_burnin,
                thin=args.thin, mcmc_sample=args.mcmc_sample)
    if args.method.startswith("SIRTGP"):
        model.fit_si(mute=True)
    else:
        model.fit_s(mute=True)

    post_res = model.post_means()
    ypred = model.predict_score(X_test, X0_test).reshape(-1, S, 2, 6)
    accu = strange_funcs.evaluate_chr_accu(ypred.numpy(), y_test)
    print(f"replicate {i} finished: {np.round(accu, 3)}")
    return {"accuracy": accu, "logll": model.loglik_y, "post_res": post_res}


def run_replicates(func, n_sim, process):
    """Run func(i) for each replicate, serially or in `process` spawned workers.

    Workers are started with 'spawn' so each gets its own embedded R, and are
    limited to one BLAS/OpenMP thread each: otherwise every worker grabs all
    cores of the node and the run stalls (seen with STGP on a 72-core node).
    """
    if process <= 1:
        return [func(i) for i in range(n_sim)]
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"          # inherited by the spawned workers
    with mp.get_context("spawn").Pool(processes=process) as pool:
        return pool.map(func, range(n_sim))


def main():
    args = get_args()
    setting = f"sim_pr_{args.peak_ratio}_sig2_{args.sigma_2}_tau2_{args.tau_2}"
    data_path = os.path.abspath(os.path.join(args.data_dir, f"{setting}.pickle"))
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Models load GP basis files from data/ relative to the repository root.
    os.chdir(REPO)

    sim_data = load_pickle(data_path)["sim_data"]
    result = run_replicates(partial(fit, sim_data=sim_data, args=args), args.n_sim, args.process)

    save_pickle(result, os.path.join(out_dir, f"{setting}_{args.method}.pickle"))

    accu = np.array([r["accuracy"] for r in result])
    mean, sd = accu.mean(0).round(3), accu.std(0).round(3)
    print(f"{args.method} mean accuracy: {mean}  sd: {sd}")

    eval_path = os.path.join(out_dir, "sim_accuracy.csv")
    new_file = not os.path.exists(eval_path)
    with open(eval_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["setting", "method", "char_accuracy_mean", "char_accuracy_sd"])
        w.writerow([setting, args.method, list(mean), list(sd)])


if __name__ == "__main__":
    main()
