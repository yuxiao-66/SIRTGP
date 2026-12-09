"""
Compute per-subject accuracy curves on the real EEG data (accuracy after 1, ..., 15
stimulus sequences) for each MCMC chain, over two posterior windows:
  burnin = 0    : all 6000 iterations
  burnin = 5000 : last 1000 iterations

Reads the checkpoints written by run/run_*.py. Precomputed curves for all 55 subjects
and four models are included in output/real/accu_curves/, so this step can be skipped.

Usage:
  python analysis/compute_accu_curves.py --model sirtgp --subject_id 1 \
      --data_dir /path/to/data --ckpt_base_dir /path/to/results

Output:
  <out_dir>/s{id}_{model}_accu_curve.csv
  columns: subject, model, burnin, end, source (chain0/1/2), seq_1 ... seq_15
"""

import os, sys, csv, argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strange_funcs
from model.utils import load_pickle
from make_est_pickles import (CKPT_SUBDIR, CKPT_TAG, POLY, A, B, N_SEQ,
                              load_test_data, predict_window)

WINDOWS = [(0, 6000), (5000, 6000)]   # (burnin, end)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",         required=True, choices=list(CKPT_SUBDIR.keys()))
    p.add_argument("--data_dir",      required=True, help="Directory containing s01.mat ... s55.mat")
    p.add_argument("--ckpt_base_dir", required=True, help="--out_dir used for run/run_*.py")
    p.add_argument("--subject_id",    type=int, default=None)
    p.add_argument("--out_dir",       default="output/real/accu_curves")
    args = p.parse_args()

    if args.subject_id is None:
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        if task is None:
            sys.exit("Need --subject_id or SLURM_ARRAY_TASK_ID")
        args.subject_id = int(task)

    sid = args.subject_id
    data_dir  = os.path.abspath(args.data_dir)
    ckpt_dir  = os.path.join(os.path.abspath(args.ckpt_base_dir), CKPT_SUBDIR[args.model])
    out_dir   = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    is_sirtgp = args.model in ("sirtgp", "sirtgp_logit")
    is_logit  = args.model in ("sirtgp_logit", "rtgp_logit")

    chains = []
    for c in range(3):
        cp = os.path.join(ckpt_dir,
                          f"s{sid:02d}_chain{c}_{CKPT_TAG[args.model]}_poly{POLY}_a{A}_b{B}_checkpoint.pickle")
        if os.path.exists(cp):
            chains.append((c, load_pickle(cp)["mcmc"]))
        else:
            print(f"  Missing chain{c}: {cp}")
    if not chains:
        sys.exit(f"s{sid:02d}: no chains found in {ckpt_dir}")

    X_test, X0_test, y_test, ns1, ns2 = load_test_data(sid, data_dir)
    n_trials = y_test.shape[0]

    rows = []
    for burnin, end in WINDOWS:
        for c, mcmc in chains:
            prob = predict_window(mcmc, burnin, end, X_test, X0_test, ns1, ns2, is_sirtgp, is_logit)
            curve = strange_funcs.evaluate_chr_accu(prob.reshape(n_trials, N_SEQ, 2, 6).numpy(), y_test)
            row = {"subject": f"s{sid:02d}", "model": args.model,
                   "burnin": burnin, "end": end, "source": f"chain{c}"}
            row.update({f"seq_{i + 1}": round(float(a), 4) for i, a in enumerate(curve)})
            rows.append(row)

    out_path = os.path.join(out_dir, f"s{sid:02d}_{args.model}_accu_curve.csv")
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
