"""Create training data for the repair-scope classifier.

For every disruption in training episodes we record the planner-side features of every
remaining operation and label it 1 if the lexicographic oracle (best weighted tardiness,
then fewest changes within +slack of it) moved it to another machine or changed its
machine predecessor. Training seeds never overlap evaluation seeds.

  python make_labels.py --instances mk01 mk02 ... --seeds 0 12 --budget 2 --procs 4
"""
from __future__ import annotations

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common
from smartreschedule import episode as E
from smartreschedule.features import op_features
from smartreschedule.policies import lex

OUT = common.RESULTS / "labels"


def one(args):
    name, seed, budget, slack, workers = args
    f = OUT / f"{name}_s{seed}.pkl"
    if f.exists():
        return name, seed, "cached"
    inst, plan, C0 = common.get_initial(name)
    rows = []
    ep_seed = seed

    def oracle(i, st, new_ops, b, workers=workers, seed=None):
        rem, X, _ = op_features(i, st, set(new_ops))
        d = lex(i, st, new_ops, budget, workers=workers, slack=slack)
        cs = E.change_stats(i, st.base, d.plan, st.now)
        y = np.array([o in cs["changed_set"] for o in rem], dtype=np.int8)
        rows.append({"instance": name, "seed": ep_seed, "t": st.now, "rem": rem, "X": X, "y": y,
                     "rush": bool(new_ops), "n_remaining": len(st.remaining)})
        return d

    E.run_episode(inst, plan, C0, oracle, common.scenario_for(name), 50_000 + seed, budget, workers)
    f.write_bytes(pickle.dumps(rows))
    return name, seed, sum(len(r["y"]) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", default=[f"mk{i:02d}" for i in range(1, 9)])
    ap.add_argument("--seeds", nargs=2, type=int, default=[0, 12])
    ap.add_argument("--budget", type=float, default=2.0)
    ap.add_argument("--slack", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in a.instances:
        common.get_initial(n)
    jobs = [(n, s, a.budget, a.slack, a.workers) for n in a.instances for s in range(*a.seeds)]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, f in enumerate(as_completed([ex.submit(one, j) for j in jobs])):
            print(i + 1, len(jobs), *f.result(), flush=True)


if __name__ == "__main__":
    main()
