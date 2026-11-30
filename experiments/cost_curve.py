"""Combined-cost sensitivity: which method is cheapest when one structural change costs
lambda_eval x (mean operation time) of weighted tardiness.

lambda_eval is an EVALUATION weight chosen by the plant; it is not the lam_in that ARS uses
inside its own CP model. Totals are summed over all (instance, seed) pairs; significance is a
paired Wilcoxon test against the cheapest method at each lambda_eval.

  python experiments/cost_curve.py results/test_final.csv
"""
from __future__ import annotations

import argparse

import pandas as pd
from scipy.stats import wilcoxon

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--lams", nargs="+", type=float, default=[0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2])
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    pb = {i: common.load_instance(i).mean_p() for i in d.instance.unique()}
    d["pbar"] = d.instance.map(pb)
    rows = []
    for lam in a.lams:
        d["c"] = d.w_tard + lam * d.pbar * d.changed
        p = d.pivot_table(index=["instance", "seed"], columns="policy", values="c").dropna()
        tot = p.sum().sort_values()
        best = tot.index[0]
        for q in tot.index:
            diff = p[q] - p[best]
            pv = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            rows.append({"lambda_eval": lam, "policy": q, "rank": list(tot.index).index(q) + 1,
                         "total_cost": round(tot[q]), "vs_best_%": round(100 * (tot[q] / tot[best] - 1), 1),
                         "p_vs_best": round(pv, 4)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(a.csv.replace(".csv", "_cost_curve.csv"), index=False)


if __name__ == "__main__":
    main()
