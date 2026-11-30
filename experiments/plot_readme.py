"""README 成果圖：python experiments/plot_readme.py results/eval_mk.csv docs/img/mk_results.png [en]"""
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]

en = len(sys.argv) > 3 and sys.argv[3] == "en"
d = pd.read_csv(sys.argv[1])
if en:
    names = {"ars_rule": "ARS", "full": "Full\nreschedule", "lex": "Two-stage", "weighted_l1": "Weighted\nλ=1",
             "matchup": "Match-up", "rightshift": "Right\nshift"}
    cols = [("w_tard", "Weighted tardiness"), ("changed", "Changed operations"),
            ("near_changed", "Changes within the current shift")]
    lo = "\n(lower is better)"
    note = ("Blue: ARS (this project)\nGray: other rescheduling methods\n\n"
            "Brandimarte MK01/04/06/08/09/10\n× 15 test scenarios = 90 runs, mean\n1 s solver time per event")
else:
    names = {"ars_rule": "ARS", "full": "全部重排", "lex": "兩階段法", "weighted_l1": "加權\nλ=1",
             "matchup": "match-up", "rightshift": "全部順延"}
    cols = [("w_tard", "加權遲交"), ("changed", "改動的工序數"), ("near_changed", "本班內的改動")]
    lo = "（越低越好）"
    note = ("藍色：ARS（本專案）\n灰色：其他重排方法\n\n"
            "Brandimarte MK01/04/06/08/09/10\n× 15 個測試情境 = 90 組，取平均\n每次重排計算 1 秒")
d = d[d.policy.isin(names)]
m = d.groupby("policy")[[c for c, _ in cols]].mean()
order = [p for p in names if p in m.index]

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for a, (c, t) in zip(axes.flat, cols):
    a.bar([names[p] for p in order], m.loc[order, c],
          color=["#2b6cb0" if p == "ars_rule" else "#a0aec0" for p in order])
    for i, v in enumerate(m.loc[order, c]):
        if v == 0:
            a.text(i, 0, "0", ha="center", va="bottom", fontsize=11)
    a.set_title(t + lo, fontsize=12)
    a.tick_params(axis="x", labelsize=10)
axes.flat[-1].axis("off")
axes.flat[-1].text(0.05, 0.5, note, fontsize=12, va="center")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=130)
print(m.loc[order].round(1))
