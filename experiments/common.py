"""Shared helpers for experiment scripts: instance registry, cached initial plans,
parallel episode runner with a resumable CSV."""
from __future__ import annotations

import csv
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartreschedule.episode import Scenario, initial_plan, run_episode  # noqa: E402
from smartreschedule.instance import load_benchmark  # noqa: E402
from smartreschedule.packaging import generate_orders, load_packaging  # noqa: E402

RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"


def load_instance(name: str):
    if name == "packaging":
        return load_packaging(time_scale=10)
    if name.startswith("packgen"):                 # packgen-<orders>-<copies>-<seed>
        _, n, c, s = name.split("-")
        return generate_orders(int(n), int(s), machine_copies=int(c), time_scale=10)
    if name.startswith("sd2-"):                    # sd2-<jobs>-<machines>-<ops per job>-<seed>
        from smartreschedule.instance import sd2_instance
        _, j, m, t, s = name.split("-")
        return sd2_instance(int(j), int(m), int(t), int(s))
    if name.startswith("dyn-"):                    # dyn-<jobs>-<machines>-<ops>-<util %>-<seed>
        from smartreschedule.instance import dyn_instance
        _, j, m, t, u, s = name.split("-")
        return dyn_instance(int(j), int(m), int(t), int(u) / 100, int(s))
    return load_benchmark(name)


def init_budget(name: str) -> float:
    return 60.0 if name.startswith(("pack", "sd2", "dyn")) else 10.0


def get_initial(name: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"init_{name}.pkl"
    inst = load_instance(name)
    if f.exists():
        plan = pickle.loads(f.read_bytes())
    else:
        plan = initial_plan(inst, init_budget(name))
        f.write_bytes(pickle.dumps(plan))
    C0 = max(e for _, _, e in plan.values())
    return inst, plan, C0


def scenario_for(name: str, **kw) -> Scenario:
    base = dict(n_breakdowns=3, severity=0.10, sigma=0.5, n_rush=1, dur_noise=0.10)
    if name.startswith("pack"):
        base.update(n_breakdowns=4, severity=0.04)
    base.update(kw)
    return Scenario(**base)


def _job(args):
    name, pol_name, seed, budget, workers, sc_kw, model_path, tag = args
    from smartreschedule.policies import make_policies
    from smartreschedule.selector import ACTIONS, Selector, els_policy, oracle_policy
    model = pickle.loads(Path(model_path).read_bytes()) if model_path else None
    inst, plan, C0 = get_initial(name)
    from smartreschedule.alns import alns as _alns
    opm = pickle.loads((RESULTS / "models" / "lightgbm.pkl").read_bytes()) if (RESULTS / "models" / "lightgbm.pkl").exists() else None
    extra = {f"alns_l{l}": _alns(lam=l, op_model=opm, name=f"alns_l{l}") for l in (0.1, 0.3, 1.0)}
    extra["alns_nolearn"] = _alns(lam=0.3, op_model=None, name="alns_nolearn")
    from smartreschedule.robust import rars as _rars
    extra["rars"] = _rars(lam=0.3)
    extra["rars_l0.1"] = _rars(lam=0.1)
    extra["rars_q2"] = _rars(lam=0.3, quantiles=(0.5, 0.8))
    extra["alns_nosa"] = _alns(lam=0.3, op_model=opm, t0_temp=0.0, name="alns_nosa")
    # head-room reference only (NOT a fair competitor): full re-optimisation with 30 s per event
    from smartreschedule.policies import weighted as _weighted
    _full = _weighted(0.01)
    extra["full_30s"] = lambda i, st, new, budget, workers=8, seed=0, **k: _full(i, st, new, 30.0, workers, seed)
    if isinstance(model, Selector) or (model is not None and hasattr(model, "choose")):
        pols = make_policies(None)
        pols["els"] = els_policy(model, lambda i: C0)
        from smartreschedule.selector import els_verify_policy
        pols["els_v1"] = els_verify_policy(model, lambda i: C0, k=1)
        pols["els_v2"] = els_verify_policy(model, lambda i: C0, k=2)
        pols["oracle"] = oracle_policy(getattr(model, "lam", 0.5))
        for a, f in ACTIONS.items():
            pols.setdefault(f"act_{a}", f)
    else:
        theta = getattr(model, "theta_", 0.5) if model is not None else 0.5
        pols = make_policies(model, theta_ml=theta)
    pols.update(extra)
    t = time.perf_counter()
    res = run_episode(inst, plan, C0, pols[pol_name], scenario_for(name, **sc_kw), seed, budget, workers)
    res.update(instance=name, policy=pol_name, seed=seed, budget=budget, tag=tag,
               wall_s=round(time.perf_counter() - t, 2), **{f"sc_{k}": v for k, v in sc_kw.items()})
    return res


def run_grid(out: Path, instances, policies, seeds, budget, workers=4, procs=4, sc_kw=None,
             model_path=None, tag=""):
    sc_kw = sc_kw or {}
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as fh:
            for r in csv.DictReader(fh):
                done.add((r["instance"], r["policy"], int(r["seed"]), r.get("tag", "")))
    for name in instances:          # build caches serially (avoid races)
        get_initial(name)
    jobs = [(n, p, s, budget, workers, sc_kw, model_path, tag) for n in instances for p in policies
            for s in seeds if (n, p, s, tag) not in done]
    print(f"{len(jobs)} episodes to run -> {out}", flush=True)
    writer, fh = None, None
    with ProcessPoolExecutor(max_workers=procs) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            r.pop("changed_set", None)
            if fh is None:
                new = not out.exists()
                fh = out.open("a", newline="")
                writer = csv.DictWriter(fh, fieldnames=list(r.keys()))
                if new:
                    writer.writeheader()
            writer.writerow(r)
            fh.flush()
            if i % 10 == 0:
                print(f"  {i + 1}/{len(jobs)} {r['instance']} {r['policy']} s{r['seed']} "
                      f"wT={r['w_tard']} chg={r['changed']} {r['wall_s']}s", flush=True)
    if fh:
        fh.close()
