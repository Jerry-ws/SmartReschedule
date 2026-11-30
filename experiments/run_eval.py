"""One entry point that regenerates the main result tables.

  python experiments/run_eval.py mk      -> results/eval_mk.csv     (rule ARS vs baselines, 90 pairs)
  python experiments/run_eval.py final   -> results/test_final.csv  (event-level AI selector, one-shot test)
  python experiments/run_eval.py scale   -> results/eval_scale.csv  (packaging plant + large MK, 2 s)

The runner is resumable: rows already in the CSV are skipped. Test seeds 100-114 were never
used for training or tuning (training seeds 0-15, tuning seeds 200-207).
"""
from __future__ import annotations

import argparse

import common

MK = ["mk01", "mk04", "mk06", "mk08", "mk09", "mk10"]
BASE = ["rightshift", "full", "weighted_l0.3", "weighted_l1", "lex", "matchup", "ars_rule"]
PRESETS = {
    "mk": dict(out="eval_mk.csv", instances=MK, policies=BASE + ["weighted_l3", "ars_ml"],
               seeds=range(100, 115), budget=1.0, model="models/lightgbm.pkl", tag=""),
    "final": dict(out="test_final.csv", instances=MK, policies=BASE + ["els", "act_mu0.5"],
                  seeds=range(100, 115), budget=1.0, model="models/selector_lgb_cls_lam0.3.pkl", tag="final"),
    "scale": dict(out="eval_scale.csv", instances=["packaging", "mk13", "mk14", "mk15", "packgen-100-1-1"],
                  policies=BASE, seeds=range(100, 110), budget=2.0, model=None, tag=""),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", choices=PRESETS)
    ap.add_argument("--procs", type=int, default=3, help="parallel episodes (keep low to avoid CPU contention)")
    ap.add_argument("--workers", type=int, default=4, help="CP-SAT threads per episode")
    a = ap.parse_args()
    p = PRESETS[a.preset]
    model = str(common.RESULTS / p["model"]) if p["model"] else None
    common.run_grid(common.RESULTS / p["out"], p["instances"], p["policies"], list(p["seeds"]), p["budget"],
                    workers=a.workers, procs=a.procs, model_path=model, tag=p["tag"])


if __name__ == "__main__":
    main()
