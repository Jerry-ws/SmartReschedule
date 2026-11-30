"""Statistics for an evaluation CSV.

* per instance x policy: mean and 95 % bootstrap CI of every KPI
* paired tests (same seed = same world, common random numbers) of a target policy
  against every other: Wilcoxon signed-rank, Holm-corrected, Cliff's delta, win rate
* Pareto check: is a policy dominated (worse or equal on BOTH weighted tardiness and
  changed ops, strictly worse on one) by another policy's mean?
* figure: tardiness vs changes per instance

  python analyze.py results/eval_main.csv --target ars_ml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

KPI = ["w_tard", "tardy_jobs", "otd_pct", "changed", "near_changed", "reassigned",
       "setup_total", "makespan", "solve_mean", "solve_p95", "free_frac"]


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = r.choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (inst, pol), g in d.groupby(["instance", "policy"]):
        r = {"instance": inst, "policy": pol, "n": len(g)}
        for k in KPI:
            if k in g:
                r[k] = g[k].mean()
                lo, hi = boot_ci(g[k])
                r[f"{k}_ci"] = (hi - lo) / 2
        rows.append(r)
    s = pd.DataFrame(rows)
    s["dominated_by"] = ""
    for inst, g in s.groupby("instance"):
        for i, a in g.iterrows():
            dom = [b.policy for _, b in g.iterrows() if b.policy != a.policy
                   and b.w_tard <= a.w_tard and b.changed <= a.changed
                   and (b.w_tard < a.w_tard or b.changed < a.changed)]
            s.loc[i, "dominated_by"] = ",".join(dom)
    return s


def paired(d: pd.DataFrame, target: str, metrics=("w_tard", "changed", "near_changed")) -> pd.DataFrame:
    rows = []
    for inst, g in d.groupby("instance"):
        piv = {m: g.pivot_table(index="seed", columns="policy", values=m) for m in metrics}
        for other in sorted(set(g.policy) - {target}):
            for m in metrics:
                p = piv[m]
                if target not in p or other not in p:
                    continue
                x = p[[target, other]].dropna()
                if len(x) < 5:
                    continue
                diff = x[target] - x[other]
                try:
                    pv = wilcoxon(x[target], x[other], zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
                except ValueError:
                    pv = 1.0
                rows.append({"instance": inst, "vs": other, "metric": m, "n": len(x),
                             "target_mean": x[target].mean(), "other_mean": x[other].mean(),
                             "rel_diff_pct": 100 * diff.mean() / max(1e-9, abs(x[other].mean())),
                             "win_rate": (diff < 0).mean(), "tie_rate": (diff == 0).mean(),
                             "cliffs_delta": cliffs(x[target], x[other]), "p": pv})
    r = pd.DataFrame(rows)
    if len(r):
        r["p_holm"] = holm(r["p"].to_numpy())
    return r


def plot(s: pd.DataFrame, out: Path, highlight=("ars_ml", "ars_rule")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    insts = list(s.instance.unique())
    fig, axes = plt.subplots(1, len(insts), figsize=(4.2 * len(insts), 3.6), squeeze=False)
    for ax, inst in zip(axes[0], insts):
        g = s[s.instance == inst]
        for _, r in g.iterrows():
            hl = any(r.policy.startswith(h) for h in highlight)
            ax.errorbar(r.changed, r.w_tard, xerr=r.get("changed_ci", 0), yerr=r.get("w_tard_ci", 0),
                        fmt="o" if hl else "s", color="#c2410c" if hl else "#475569",
                        ms=7 if hl else 5, capsize=2, lw=0.8)
            ax.annotate(r.policy, (r.changed, r.w_tard), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_title(inst, fontsize=10)
        ax.set_xlabel("changed operations per run")
        ax.set_ylabel("weighted tardiness")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", default="ars_ml")
    a = ap.parse_args()
    f = Path(a.csv)
    d = pd.read_csv(f)
    s = summarize(d)
    s.to_csv(f.with_name(f.stem + "_summary.csv"), index=False)
    cols = ["instance", "policy", "n", "w_tard", "w_tard_ci", "otd_pct", "changed", "changed_ci",
            "near_changed", "solve_mean", "free_frac", "dominated_by"]
    print(s[[c for c in cols if c in s]].round(2).to_string(index=False))
    if a.target in set(d.policy):
        p = paired(d, a.target)
        p.to_csv(f.with_name(f.stem + f"_paired_{a.target}.csv"), index=False)
        print(p.round(3).to_string(index=False))
    plot(s, f.with_name(f.stem + "_pareto.png"))


if __name__ == "__main__":
    main()
