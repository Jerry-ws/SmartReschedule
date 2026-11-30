"""Run many (rule, seed) fab simulations in parallel and append KPI rows to a CSV.
  python experiments/fab/batch.py OUT.csv --rules fifo cr qt_urgency qt_gate:1 --seeds 0 1 --days 6 --warmup 2
A rule 'qt_gate:2' means qt_gate with alpha = 2.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(args):
    rule, seed, days, warmup, dataset = args
    import run_fab
    name, _, a = rule.partition(":")
    inst, wall = run_fab.run(dataset, days, name, seed, warmup_days=warmup, alpha=float(a) if a else 1.0)
    return {"rule": rule, "seed": seed, "dataset": dataset, **run_fab.kpis(inst, days, warmup), "wall_s": round(wall)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rules", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--days", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--dataset", default="SMT2020_HVLM")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["rule"], int(r["seed"])) for r in csv.DictReader(out.open())}
    jobs = [(r, s, a.days, a.warmup, a.dataset) for r in a.rules for s in a.seeds if (r, s) not in done]
    print(len(jobs), "runs", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        for f in as_completed([ex.submit(one, j) for j in jobs]):
            row = f.result()
            new = not out.exists()
            with out.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print(row["rule"], row["seed"], row["cqt_violation_%"], row["wafers_out"], row["mean_CT_days"], flush=True)
