"""Paired comparison of fab dispatching rules on the same seeds (Wilcoxon, Holm-corrected).
  python experiments/fab/analyze_fab.py results/fab_test.csv --target qt_gate:2
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = [("cqt_violation_%", "lower"), ("cqt_violations", "lower"), ("cqt_excess_h_per_violation", "lower"),
           ("wafers_out", "higher"), ("mean_CT_days", "lower"), ("on_time_%", "higher"), ("wip_end", "lower")]


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", default="qt_gate:2")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    print("runs per rule:", d.groupby("rule").seed.nunique().to_dict())
    print(d.groupby("rule")[[m for m, _ in METRICS]].mean().round(2).to_string(), "\n")
    rows = []
    for m, better in METRICS:
        p = d.pivot_table(index="seed", columns="rule", values=m).dropna()
        for q in p.columns:
            if q == a.target:
                continue
            diff = p[a.target] - p[q]
            pv = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            wins = (diff < 0).sum() if better == "lower" else (diff > 0).sum()
            rows.append({"metric": m, "vs": q, "target_mean": round(p[a.target].mean(), 2),
                         "other_mean": round(p[q].mean(), 2),
                         "rel_%": round(100 * (p[a.target].mean() / p[q].mean() - 1), 1) if p[q].mean() else np.nan,
                         "target_better_in": f"{wins}/{len(p)}", "p": pv})
    r = pd.DataFrame(rows)
    r["p_holm"] = np.nan
    for m in r.metric.unique():                     # Holm within each metric across opponents
        k = r.metric == m
        r.loc[k, "p_holm"] = holm(r.loc[k, "p"].values)
    r["p"] = r.p.round(4)
    r["p_holm"] = r.p_holm.round(4)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
