"""Event-level training data: at every disruption of a training episode, solve all actions
on the same state and record (event features, T_a, changed_a, near_a) for every action.
The episode itself continues with the rule-based ARS (behaviour policy).

  python make_event_data.py --instances mk01 ... mk10 --seeds 0 12
"""
from __future__ import annotations

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import common
from smartreschedule import episode as E
from smartreschedule.selector import ACTION_NAMES, ACTIONS, evaluate_actions, event_features

OUT = common.RESULTS / "event_data"


def one(args):
    name, seed, budget, workers, tag = args
    f = OUT / f"{tag}{name}_s{seed}.pkl"
    if f.exists():
        return name, seed, "cached"
    inst, plan, C0 = common.get_initial(name)
    rows = []

    def behaviour(i, st, new_ops, b, workers=workers, seed=None):
        x = event_features(i, st, new_ops, C0)
        res = evaluate_actions(i, st, new_ops, budget, workers)
        rows.append({"instance": name, "seed": ep_seed, "t": st.now, "x": x, "pbar": i.mean_p(),
                     "n_rem": len(st.remaining),
                     "res": {a: (v[0], v[1], v[2], v[4]) for a, v in res.items()}})
        d = ACTIONS["ars"](i, st, new_ops, budget, workers=workers)
        return d

    ep_seed = seed
    E.run_episode(inst, plan, C0, behaviour, common.scenario_for(name), 50_000 + seed, budget, workers)
    f.write_bytes(pickle.dumps(rows))
    return name, seed, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", default=[f"mk{i:02d}" for i in range(1, 11)])
    ap.add_argument("--seeds", nargs=2, type=int, default=[0, 12])
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in a.instances:
        common.get_initial(n)
    jobs = [(n, s, a.budget, a.workers, a.tag) for n in a.instances for s in range(*a.seeds)]
    with ProcessPoolExecutor(a.procs) as ex:
        for i, f in enumerate(as_completed([ex.submit(one, j) for j in jobs])):
            print(i + 1, len(jobs), *f.result(), flush=True)


if __name__ == "__main__":
    main()
