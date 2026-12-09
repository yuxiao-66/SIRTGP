"""
Summarize simulation results as reported in the paper (Supplement Tables S1-S2).

Prediction accuracy (Table S1)
    For each setting and method, the 50 replicates x 5 sequence-level character
    accuracies (accuracy after 1, 2, ..., 5 sequences) are pooled:
        Mean = average over all 250 values,  SD = their standard deviation.
    The accuracy using all 5 sequences (mean and SD over replicates) is also printed.

Selection accuracy (Table S2), for SIRTGP_* and SWLDA
    True support      nu_k(t)     = 1{|alpha_1k(t) - alpha_0k(t)| > 0}
    SIRTGP estimate   nu_hat_k(t) = 1{|beta_hat_k(t)| > 0}, where beta_hat is the
                      median-probability-model estimate: the posterior mean of beta
                      (post_means()[0]) where the posterior inclusion probability
                      (posterior mean of the 0/1 threshold indicator, post_means()[4])
                      exceeds 0.5, and 0 elsewhere
    SWLDA estimate    nu_hat_k(t) = 1{selected weight != 0}
    ESWR = share of true-signal time points selected (undefined, '--', for channels without signal)
    EEWR = share of non-signal time points not selected
    Reported as Mean (SD) over replicates.

Usage:
    python simulation/summarize_sim.py                                # all settings found
    python simulation/summarize_sim.py --selection 2.5 20 9           # also Table S2 for one setting
"""

import os, sys, re, glob, argparse, warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from model.utils import load_pickle
from sim_data import scaled_beta

PATTERN = re.compile(r"sim_pr_(?P<pr>[\d.]+)_sig2_(?P<s2>\d+)_tau2_(?P<t2>\d+)_(?P<method>\w+)\.pickle$")


def accuracy_table(res_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(res_dir, "sim_pr_*.pickle"))):
        m = PATTERN.search(os.path.basename(path))
        if not m:
            continue
        accu = np.array([np.asarray(r["accuracy"], dtype=float) for r in load_pickle(path)])  # (n_sim, S)
        rows.append((float(m["pr"]), int(m["s2"]), int(m["t2"]), m["method"],
                     accu.mean(), accu.std(), accu[:, -1].mean(), accu[:, -1].std(), accu.shape[0]))
    print(f"{'alpha':>5} {'sigma2':>6} {'tau2':>4}  {'method':<14} {'pooled Mean (SD)':>17}   {'all-S Mean (SD)':>16}  n_sim")
    for pr, s2, t2, meth, m, s, m5, s5, n in rows:
        print(f"{pr:>5} {s2:>6} {t2:>4}  {meth:<14} {m:8.3f} ({s:.3f})   {m5:8.3f} ({s5:.3f})  {n}")


def selection_rates(selected, truth):
    """selected, truth: (K, T) boolean. Returns ESWR, EEWR per channel (NaN if undefined)."""
    pos, neg = truth.sum(1), (~truth).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        eswr = np.where(pos > 0, (selected & truth).sum(1) / pos, np.nan)
        eewr = np.where(neg > 0, (~selected & ~truth).sum(1) / neg, np.nan)
    return eswr, eewr


def beta_hat_mpm(post_res):
    """Median-probability-model estimate of beta, shape (K, T)."""
    post_beta = np.asarray(post_res[0], dtype=float)        # (T, K)
    incl_prob = np.asarray(post_res[4], dtype=float)        # (T, K)
    return (post_beta * (incl_prob > 0.5)).T


def selection_table(res_dir, pr, s2, t2):
    beta = scaled_beta(pr)
    truth = np.abs(beta[:, 1, :] - beta[:, 0, :]) > 0          # (K, T)
    setting = f"sim_pr_{pr}_sig2_{s2}_tau2_{t2}"
    fmt = lambda x: "    --       " if np.isnan(x[0]) else f"{x[0]:.3f} ({x[1]:.3f})"

    for path in sorted(glob.glob(os.path.join(res_dir, f"{setting}_*.pickle"))):
        method = PATTERN.search(os.path.basename(path))["method"]
        res = load_pickle(path)
        if method.startswith("SIRTGP"):
            sels = [np.abs(beta_hat_mpm(r["post_res"])) > 0 for r in res]
        elif method == "SWLDA" and "w" in res[0]:
            sels = [np.asarray(r["w"]) != 0 for r in res]
        else:
            continue
        rates = np.array([selection_rates(sel, truth) for sel in sels])  # (n_sim, 2, K)
        with warnings.catch_warnings():   # ESWR is all-NaN on channels without signal
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, sd = np.nanmean(rates, 0), np.nanstd(rates, 0)
        for j, name in enumerate(["ESWR", "EEWR"]):
            cells = [fmt((mean[j, k], sd[j, k])) for k in range(truth.shape[0])]
            print(f"{name}  {method:<14} " + "  ".join(cells))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res_dir", default=os.path.join(REPO, "results", "sim"))
    p.add_argument("--selection", nargs=3, metavar=("PR", "SIGMA2", "TAU2"),
                   help="also report ESWR / EEWR for this setting")
    args = p.parse_args()

    accuracy_table(args.res_dir)
    if args.selection:
        pr, s2, t2 = float(args.selection[0]), int(args.selection[1]), int(args.selection[2])
        print(f"\nSelection accuracy, alpha={pr}, sigma2={s2}, tau2={t2}  (channels 1..K)")
        selection_table(args.res_dir, pr, s2, t2)


if __name__ == "__main__":
    main()
