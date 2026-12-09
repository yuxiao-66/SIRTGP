"""
Run the competing machine-learning methods on real EEG data for one subject.

Methods (settings as used for the real-data results in the paper):
  LR      LogisticRegression(max_iter=3000)
  SVC     linear SVM fitted by SGD: SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3),
          scored with decision_function
  RF      RandomForestClassifier(n_estimators=1000, max_depth=3, max_features='sqrt')
  XGB     XGBClassifier(n_estimators=1000, learning_rate=0.02, max_depth=5,
                        colsample_bytree=0.8, gamma=10)
  EEGNet  EEGNet (batch_size=32, epochs=10, kernLength=128, dropoutRate=0.5)
  SWLDA   stepwise LDA (penter=0.1, premove=0.15, maxiter=10)

Each method is trained on the subject's training session and evaluated on the test
session; character accuracy is computed after 1, 2, ..., 15 stimulus sequences.

Extra dependencies: requirements-ml.txt (scikit-learn, xgboost; tensorflow for EEGNet).

Usage:
  python run/run_ml.py --subject_id 1 --data_dir /path/to/data --out_dir /path/to/results
  python run/run_ml.py --subject_id 1 --methods LR SWLDA --data_dir ... --out_dir ...

Output:
  <out_dir>/real_ml/s{id}_{method}.pickle = {'method', 'accu' (15 sequences), 'subject_id', 'seed'}
"""

import os, sys, argparse, pickle, random
import numpy as np
import mat73

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import strange_funcs

METHODS = ["LR", "SVC", "RF", "XGB", "EEGNet", "SWLDA"]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   required=True, help="Directory containing s01.mat ... s55.mat")
    p.add_argument("--out_dir",    required=True, help="Directory to store results")
    p.add_argument("--subject_id", type=int, default=1)
    p.add_argument("--methods",    nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seed",       type=int, default=0)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_model(method, n_channel, n_time, seed):
    """Build an unfitted classifier; imports are local so unused libraries are not required."""
    if method == "LR":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=3000)
    if method == "SVC":
        from sklearn.linear_model import SGDClassifier
        return SGDClassifier(loss="hinge", max_iter=1000, tol=1e-3, random_state=seed)
    if method == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=1000, max_depth=3, max_features="sqrt",
                                      random_state=0, n_jobs=-1)
    if method == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=1000, learning_rate=0.02, max_depth=5,
                             colsample_bytree=0.8, gamma=10, objective="binary:logistic",
                             n_jobs=-1, random_state=seed)
    if method == "EEGNet":
        from model.EEGModels import EEGNetWrapper
        return EEGNetWrapper(n_channel=n_channel, n_time=n_time, batch_size=32, epochs=10,
                             kernLength=128, dropoutRate=0.5)
    if method == "SWLDA":
        from model.swlda import Swlda
        return Swlda(penter=0.1, premove=0.15, maxiter=10)
    raise ValueError(f"unknown method {method}")


def score(clf, method, X):
    """Flash-level score: decision function for the SGD-fitted SVM, P(target) otherwise."""
    if method == "SVC":
        return clf.decision_function(X)
    prob = clf.predict_proba(X)
    return prob[:, 1] if prob.ndim == 2 else prob


def main():
    args = get_args()

    EEG = mat73.loadmat(os.path.join(args.data_dir, f"s{args.subject_id:02d}.mat"))
    X_train, y_train = strange_funcs.processRun2(EEG["train"])
    X_test,  y_test  = strange_funcs.processRun2(EEG["test"])
    n_channel, n_time = X_train.shape[-2:]
    X_train = X_train.reshape([-1, n_channel * n_time])
    X_test  = X_test.reshape([-1, n_channel * n_time])

    out_dir = os.path.join(args.out_dir, "real_ml")
    os.makedirs(out_dir, exist_ok=True)

    for method in args.methods:
        set_seed(args.seed)
        clf = get_model(method, n_channel, n_time, args.seed)
        clf.fit(X_train, y_train.flatten())
        yhat = score(clf, method, X_test).reshape(y_test.shape)
        accu = strange_funcs.evaluate_chr_accu(yhat, y_test)

        out_path = os.path.join(out_dir, f"s{args.subject_id:02d}_{method}.pickle")
        with open(out_path, "wb") as f:
            pickle.dump({"method": method, "accu": accu,
                         "subject_id": args.subject_id, "seed": args.seed}, f)
        print(f"{method}: accuracy (15 sequences) {np.round(accu, 3)} -> {out_path}")


if __name__ == "__main__":
    main()
