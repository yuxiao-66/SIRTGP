"""
Generate simulated train/test datasets for one (peak_ratio, sigma_2, tau_2) setting.

Usage (from the repository root):
    python simulation/gen_sim_data.py 19 5 3.0 20 9 --n_sim 50

Output:
    <out_dir>/sim_pr_{peak_ratio}_sig2_{sigma_2}_tau2_{tau_2}.pickle
    = {'beta': (K, 2, T) true mean responses,
       'sim_data': [ {X_train, X0_train, Y_train, X_test, X0_test, Y_test}, ... ]}   # n_sim entries

Train and test sets each contain R characters x S sequences x 12 flashes.
"""

import os, sys, argparse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from model.utils import save_pickle
from sim_data import gendata, scaled_beta


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("R", type=int, help="number of characters")
    p.add_argument("S", type=int, help="number of sequences per character")
    p.add_argument("peak_ratio", type=float)
    p.add_argument("sigma_2", type=int)
    p.add_argument("tau_2", type=int)
    p.add_argument("--n_sim", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=os.path.join(REPO, "data", "sim"))
    return p.parse_args()


def main():
    args = get_args()
    np.random.seed(args.seed)
    beta = scaled_beta(args.peak_ratio)

    sim_data = []
    for _ in range(args.n_sim):
        X_train, X0_train, Y_train = gendata(beta, args.sigma_2, args.tau_2, args.R, args.S)
        X_test,  X0_test,  Y_test  = gendata(beta, args.sigma_2, args.tau_2, args.R, args.S)
        sim_data.append({
            "X_train": X_train, "X0_train": X0_train, "Y_train": Y_train,
            "X_test":  X_test,  "X0_test":  X0_test,  "Y_test":  Y_test,
        })

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir,
                       f"sim_pr_{args.peak_ratio}_sig2_{args.sigma_2}_tau2_{args.tau_2}.pickle")
    save_pickle({"beta": beta, "sim_data": sim_data}, out)
    print(f"Saved {args.n_sim} datasets -> {out}")


if __name__ == "__main__":
    main()
