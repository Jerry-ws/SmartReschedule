"""Train the event-level action selector and measure head-room offline.

For a trade-off weight lam, the cost of action a on event e is
    c(e,a) = T(e,a) + lam * pbar * changed(e,a)
and the normalised regret r(e,a) = (c(e,a) - min_a c) / max(pbar, max_a c - min_a c).

Offline (one-step) report on validation events, per lam:
  * every fixed action, the per-event oracle, and each learned selector:
    total weighted tardiness, total changed ops, mean regret
Models (algorithm-selection literature): per-action LightGBM regressors of regret
(argmin), cost-sensitive multiclass LightGBM (sample weight = regret gap), random forest
regressors. Train seeds < --val-from, validation seeds >= --val-from.
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

import common
from smartreschedule.selector import ACTION_NAMES, ClassSel, Selector

DATA = common.RESULTS / "event_data"
MOD = common.RESULTS / "models"


def load(prefix=""):
    rows = []
    for f in sorted(DATA.glob(f"{prefix}mk*_s*.pkl")):
        seed = int(f.stem.rsplit("_s", 1)[1])
        for r in pickle.loads(f.read_bytes()):
            r["seed"] = seed
            rows.append(r)
    X = np.vstack([r["x"] for r in rows])
    T = np.array([[r["res"][a][0] for a in ACTION_NAMES] for r in rows], float)
    C = np.array([[r["res"][a][1] for a in ACTION_NAMES] for r in rows], float)
    P = np.array([r["pbar"] for r in rows])
    S = np.array([r["seed"] for r in rows])
    I = np.array([r["instance"] for r in rows])
    return X, T, C, P, S, I


def costs(T, C, P, lam):
    c = T + lam * P[:, None] * C
    lo, hi = c.min(1, keepdims=True), c.max(1, keepdims=True)
    return c, (c - lo) / np.maximum(P[:, None], hi - lo)


def fit_models(X, R, kind):
    if kind == "lgb_reg":
        return {a: LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                 random_state=0).fit(X, R[:, k]) for k, a in enumerate(ACTION_NAMES)}
    if kind == "rf_reg":
        return {a: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=4, random_state=0)
                .fit(X, R[:, k]) for k, a in enumerate(ACTION_NAMES)}
    if kind == "lgb_cls":
        y = R.argmin(1)
        srt = np.sort(R, 1)
        w = np.maximum(srt[:, 1] - srt[:, 0], 0.02)            # cost-sensitive weight
        clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                             class_weight=None, verbose=-1, random_state=0)
        clf.fit(X, y, sample_weight=w)
        return clf
    raise ValueError(kind)


def picks(model, kind, X):
    if kind == "lgb_cls":
        p = model.predict_proba(X)
        full = np.zeros((len(X), len(ACTION_NAMES)))
        full[:, model.classes_] = p
        return full.argmax(1)
    pred = np.column_stack([model[a].predict(X) for a in ACTION_NAMES])
    return pred.argmin(1)


def report(T, C, R, sel, name):
    i = np.arange(len(T))
    return {"policy": name, "T": T[i, sel].sum(), "chg": C[i, sel].sum(), "regret": R[i, sel].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-from", type=int, default=12)
    ap.add_argument("--lams", nargs="+", type=float, default=[0.1, 0.3, 0.5, 1.0, 2.0])
    ap.add_argument("--save-lam", type=float, default=None)
    ap.add_argument("--save-kind", default="lgb_reg")
    ap.add_argument("--all-data", action="store_true", help="fit the saved model on train+val")
    a = ap.parse_args()
    X, T, C, P, S, I = load()
    tr, va = S < a.val_from, S >= a.val_from
    print(f"events: train {tr.sum()} val {va.sum()}, features {X.shape[1]}")
    out = []
    for lam in a.lams:
        _, R = costs(T, C, P, lam)
        rows = [report(T[va], C[va], R[va], np.full(va.sum(), k), a_) for k, a_ in enumerate(ACTION_NAMES)]
        rows.append(report(T[va], C[va], R[va], R[va].argmin(1), "ORACLE"))
        for kind in ("lgb_reg", "rf_reg", "lgb_cls"):
            mdl = fit_models(X[tr], R[tr], kind)
            rows.append(report(T[va], C[va], R[va], picks(mdl, kind, X[va]), f"ML:{kind}"))
        df = pd.DataFrame(rows)
        ref = df[df.policy == "ars"].iloc[0]
        df["T_vs_ars_%"] = 100 * (df["T"] / ref["T"] - 1)
        df["chg_vs_ars_%"] = 100 * (df["chg"] / ref["chg"] - 1)
        df.insert(0, "lam", lam)
        out.append(df)
        print(df.round(3).to_string(index=False))
    pd.concat(out).to_csv(MOD / "selector_offline.csv", index=False)
    if a.save_lam is not None:
        _, R = costs(T, C, P, a.save_lam)
        m = (tr | va) if a.all_data else tr
        mdl = fit_models(X[m], R[m], a.save_kind)
        sel = Selector(mdl, a.save_lam, ACTION_NAMES) if a.save_kind != "lgb_cls" else ClassSel(mdl, ACTION_NAMES, a.save_lam)
        (MOD / f"selector_{a.save_kind}_lam{a.save_lam}.pkl").write_bytes(pickle.dumps(sel))
        print("saved", a.save_kind, a.save_lam)


if __name__ == "__main__":
    main()
