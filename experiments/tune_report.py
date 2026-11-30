"""Paired comparison on tuning seeds (never the test seeds)."""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv(sys.argv[1])
d["pol"] = d.policy + d.tag.fillna("").map(lambda t: f"[{t}]" if t else "")
target = sys.argv[2] if len(sys.argv) > 2 else None
g = d.groupby(["instance", "pol"])[["w_tard", "changed", "near_changed"]].mean().reset_index()
ref = g[g.pol == "ars_rule"].set_index("instance")
g["T%"] = g.apply(lambda r: 100 * (r.w_tard / max(1e-9, ref.loc[r.instance, "w_tard"]) - 1), axis=1)
g["C%"] = g.apply(lambda r: 100 * (r.changed / max(1e-9, ref.loc[r.instance, "changed"]) - 1), axis=1)
print("mean over instances, relative to ars_rule:")
print(g.groupby("pol")[["T%", "C%", "near_changed"]].mean().round(1).sort_values("C%").to_string())
for t in [p for p in d.pol.unique() if p.startswith(target or "els")]:
    for m in ["w_tard", "changed", "near_changed"]:
        p = d.pivot_table(index=["instance", "seed"], columns="pol", values=m)
        for b in ["ars_rule", "matchup", "full", "weighted_l0.3", "weighted_l1"]:
            if b not in p: continue
            x, y = p[t], p[b]; ok = x.notna() & y.notna(); x, y = x[ok], y[ok]
            diff = x - y
            pv = wilcoxon(x, y, zero_method="zsplit").pvalue if (diff != 0).any() else 1
            rel = np.nanmedian((x - y) / y.replace(0, np.nan))
            print(f"{t:16s} {m:12s} vs {b:13s} median {100*rel:6.1f}%  mean {diff.mean():8.1f} win {np.mean(diff<0):.2f} p={pv:.3f}")
