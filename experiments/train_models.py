"""Train and compare five classifiers for the repair scope.

Split: by episode seed (train seeds < 9, validation seeds 9..11), so no disruption of a
validation episode is seen in training. The decision threshold theta is chosen on the
validation set as the highest threshold that still recalls >= 90 % of the ops the oracle
had to change (missing a necessary change costs tardiness; freeing an extra op only costs
solver time). The final choice between models is made downstream (scheduling KPIs), not
here.
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier

import common
from smartreschedule.features import FEATURES

LAB = common.RESULTS / "labels"
MOD = common.RESULTS / "models"


def load(instances=None):
    rows = []
    for f in sorted(LAB.glob("*.pkl")):
        file_seed = int(f.stem.rsplit("_s", 1)[1])     # rows' own seed field is unreliable
        for r in pickle.loads(f.read_bytes()):
            r["seed"] = file_seed
            if instances and r["instance"] not in instances:
                continue
            if len(r["y"]):
                rows.append(r)
    X = np.vstack([r["X"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    g = np.concatenate([[r["seed"]] * len(r["y"]) for r in rows])
    inst = np.concatenate([[r["instance"]] * len(r["y"]) for r in rows])
    return X, y, g, inst, rows


def models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=0),
        "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                         n_jobs=4, random_state=0),
        "lightgbm": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   class_weight="balanced", random_state=0, verbose=-1, n_jobs=4),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-3,
                                                             max_iter=400, early_stopping=True, random_state=0)),
    }


def pick_theta(y, p, recall=0.90):
    order = np.sort(np.unique(np.round(p, 4)))[::-1]
    pos = y.sum()
    for th in order:
        if (p >= th)[y == 1].sum() >= recall * pos:
            return float(th)
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-from", type=int, default=9)
    a = ap.parse_args()
    X, y, g, inst, _ = load()
    tr, va = g < a.val_from, g >= a.val_from
    print(f"rows={len(y)} positives={y.mean():.3f} train={tr.sum()} val={va.sum()}")
    MOD.mkdir(parents=True, exist_ok=True)
    out = []
    for name, mdl in models().items():
        t = time.perf_counter()
        mdl.fit(X[tr], y[tr])
        fit_s = time.perf_counter() - t
        p = mdl.predict_proba(X[va])[:, 1]
        th = pick_theta(y[va], p)
        sel = p >= th
        t = time.perf_counter()
        mdl.predict_proba(X[va][:2000])
        inf_ms = 1000 * (time.perf_counter() - t) / min(2000, va.sum())
        row = {"model": name, "auc": roc_auc_score(y[va], p), "ap": average_precision_score(y[va], p),
               "theta": th, "recall": sel[y[va] == 1].mean(), "scope_frac": sel.mean(),
               "precision": y[va][sel].mean() if sel.any() else 0, "fit_s": fit_s, "infer_ms_per_op": inf_ms}
        out.append(row)
        mdl.theta_ = th
        (MOD / f"{name}.pkl").write_bytes(pickle.dumps(mdl))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    pd.DataFrame(out).to_csv(MOD / "classifier_comparison.csv", index=False)
    lgb = pickle.loads((MOD / "lightgbm.pkl").read_bytes())
    imp = pd.Series(lgb.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(MOD / "lightgbm_importance.csv")
    print(imp.head(10).round(0).to_string())


if __name__ == "__main__":
    main()
