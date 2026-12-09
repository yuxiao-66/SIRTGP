"""
Fit machine-learning baselines to every replicate of one simulation setting.

Methods: LR, SVC, RF, XGB, EEGNet, SWLDA  (default: all)
Extra dependencies: see requirements-ml.txt (scikit-learn, xgboost; tensorflow for EEGNet).

Usage:
    python simulation/run_sim_ml.py 3.0 20 9 --n_sim 50 --process 10
    python simulation/run_sim_ml.py 3.0 20 9 --methods LR SWLDA

Input:  <data_dir>/sim_pr_{pr}_sig2_{sigma_2}_tau2_{tau_2}.pickle   (from gen_sim_data.py)
Output: <out_dir>/sim_pr_{pr}_sig2_{sigma_2}_tau2_{tau_2}_{method}.pickle
            list of {'accuracy'} (SWLDA also 'w', the (K, T) selected weights), one per replicate
        <out_dir>/sim_accuracy.csv   (appends one row per method)
"""

import os, sys, argparse, csv
import multiprocessing as mp
from functools import partial

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np

import strange_funcs
import model.helper as hp
from model.utils import save_pickle, load_pickle

S = 5
K, T = hp.beta.shape[0], hp.beta.shape[2]
METHODS = ["LR", "SVC", "RF", "XGB", "EEGNet", "SWLDA"]


def get_ml(method):
    """Build an unfitted classifier; imports are local so unused libraries are not required."""
    if method == "LR":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=3000)
    if method == "SVC":
        from sklearn.svm import SVC
        return SVC(max_iter=3000, probability=True)
    if method == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=1000, max_depth=3, max_features="sqrt",
                                      random_state=0, n_jobs=1)
    if method == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=1000, learning_rate=0.02, max_depth=5,
                             colsample_bytree=0.8, gamma=10, objective="binary:logistic")
    if method == "EEGNet":
        from model.EEGModels import EEGNetWrapper
        return EEGNetWrapper(n_channel=K, n_time=T, batch_size=32, epochs=10,
                             kernLength=128, dropoutRate=0.5)
    if method == "SWLDA":
        from model.swlda import Swlda
        return Swlda()
    raise ValueError(f"unknown method {method}")


def fit(i, sim_data, method, seed):
    np.random.seed(seed)
    data = sim_data[i]
    clf = get_ml(method)
    clf.fit(data["X_train"], data["Y_train"])
    prob = clf.predict_proba(data["X_test"])
    if prob.ndim != 1:
        prob = prob[:, 1]
    accu = strange_funcs.evaluate_chr_accu(prob.reshape(-1, S, 2, 6),
                                           data["Y_test"].reshape(-1, S, 2, 6))
    res = {"accuracy": accu}
    if method == "SWLDA":
        res["w"] = clf.w.reshape(K, T)   # selected weights, used for ESWR / EEWR
    return res


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("peak_ratio", type=float)
    p.add_argument("sigma_2", type=int)
    p.add_argument("tau_2", type=int)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--n_sim", type=int, default=50)
    p.add_argument("--process", type=int, default=1, help="parallel worker processes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_dir", default=os.path.join(REPO, "data", "sim"))
    p.add_argument("--out_dir", default=os.path.join(REPO, "results", "sim"))
    return p.parse_args()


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
    os.makedirs(args.out_dir, exist_ok=True)
    sim_data = load_pickle(os.path.join(args.data_dir, f"{setting}.pickle"))["sim_data"]

    eval_path = os.path.join(args.out_dir, "sim_accuracy.csv")
    for method in args.methods:
        print(method)
        result = run_replicates(partial(fit, sim_data=sim_data, method=method, seed=args.seed),
                                args.n_sim, args.process)
        save_pickle(result, os.path.join(args.out_dir, f"{setting}_{method}.pickle"))

        accu = np.array([r["accuracy"] for r in result])
        mean, sd = accu.mean(0).round(3), accu.std(0).round(3)
        print(f"{method} mean accuracy: {mean}  sd: {sd}")

        new_file = not os.path.exists(eval_path)
        with open(eval_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["setting", "method", "char_accuracy_mean", "char_accuracy_sd"])
            w.writerow([setting, method, list(mean), list(sd)])


if __name__ == "__main__":
    main()
