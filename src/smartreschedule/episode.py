"""One simulated production run: initial plan -> disruptions -> re-planning -> KPIs.

Common random numbers: everything random (true durations, failure times, repair times,
rush orders) is drawn from ``seed`` only, so every policy faces the identical world.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .features import op_features
from .instance import Instance, Job, OpKey
from .sim import execute, sequences_from, weighted_tardiness, dispatch
from .solver import Plan, State, solve


@dataclass
class Scenario:
    n_breakdowns: int = 3
    severity: float = 0.10          # median repair = severity x initial makespan
    sigma: float = 0.5              # lognormal spread of the TRUE repair time
    n_rush: int = 1
    dur_noise: float = 0.10         # lognormal spread of true processing times
    window: tuple = (0.05, 0.70)    # events happen in this fraction of the initial makespan
    est_mode: object = "median"     # planner's repair estimate: "median" | "perfect" | quantile q


@dataclass
class Event:
    time: int
    kind: str                       # "breakdown" | "rush"
    machine: int = -1
    true_repair: int = 0
    est_repair: int = 0
    job: Job | None = None


def make_events(inst: Instance, C0: int, sc: Scenario, seed: int) -> list[Event]:
    rng = np.random.default_rng(seed)
    ev = []
    med = max(1.0, sc.severity * C0)
    for _ in range(sc.n_breakdowns):
        t = int(rng.uniform(*sc.window) * C0)
        m = int(rng.integers(inst.n_machines))
        z = rng.normal(0, sc.sigma)
        true = max(1, int(round(med * np.exp(z))))
        if sc.est_mode == "perfect":
            est = true
        elif sc.est_mode == "median":
            est = int(round(med))
        else:
            from scipy.stats import norm
            est = max(1, int(round(med * np.exp(sc.sigma * norm.ppf(float(sc.est_mode))))))
        ev.append(Event(t, "breakdown", m, true, est))
    for r in range(sc.n_rush):
        t = int(rng.uniform(*sc.window) * C0)
        src = inst.jobs[int(rng.integers(len(inst.jobs)))]
        jid = 10_000 + r
        job = Job(id=jid, ops=copy.deepcopy(src.ops), release=t, weight=3, attr=dict(src.attr), name=f"RUSH{r + 1}")
        job.due = int(t + 1.5 * job.twk() + (len(job.ops) - 1) * inst.lag)
        ev.append(Event(t, "rush", job=job))
    ev.sort(key=lambda e: (e.time, e.kind))
    return ev


def true_factors(inst: Instance, seed: int, sigma: float, keys) -> dict[OpKey, float]:
    out = {}
    for o in keys:
        r = np.random.default_rng([seed, 7, o[0], o[1]])
        out[o] = float(np.exp(r.normal(0, sigma))) if sigma > 0 else 1.0
    return out


def initial_plan(inst: Instance, time_limit: float, workers: int = 8) -> Plan:
    g = dispatch(inst, inst.ops(), {}, 0, [])
    r = solve(inst, State(now=0, remaining=inst.ops(), fixed={}), lam=0.0, time_limit=time_limit,
              workers=workers, hint=g)
    if not r.plan:
        return g
    return r.plan if weighted_tardiness(inst, r.plan)[0] <= weighted_tardiness(inst, g)[0] else g


def change_stats(inst: Instance, base: Plan, new: Plan, now: int) -> dict:
    common = [o for o in new if o in base]
    reas = {o for o in common if new[o][0] != base[o][0]}
    def preds(plan):
        p, seq = {}, {}
        for o in sorted(common, key=lambda o: (plan[o][1], o)):
            seq.setdefault(plan[o][0], []).append(o)
        for ops in seq.values():
            for a, b in zip([None] + ops, ops):
                p[b] = a
        return p
    pb, pn = preds(base), preds(new)
    reseq = {o for o in common if o not in reas and pb.get(o) != pn.get(o)}
    changed = reas | reseq
    near = {o for o in changed if base[o][1] < now + inst.shift_len}
    shift = sum(abs(new[o][1] - base[o][1]) for o in common)
    return {"reassigned": len(reas), "resequenced": len(reseq), "changed": len(changed),
            "near_changed": len(near), "start_shift": shift, "n_common": len(common),
            "changed_set": changed}


def planner_state(inst, plan: Plan, history: dict, now, events_so_far, true_dur, nominal_dur_fn):
    """Execute the current plan up to ``now`` in the real world and build what the
    planner can see at ``now``."""
    # real execution with all failures that have started by now (true repair windows)
    win: dict[int, list] = {}
    for e in events_so_far:
        if e.kind == "breakdown":
            win.setdefault(e.machine, []).append((e.time, e.time + e.true_repair))
    for v in win.values():
        v.sort()
    assign = {o: v[0] for o, v in plan.items()}
    seq = sequences_from({o: (plan[o][0], history.get(o, plan[o][1]), 0) for o in plan}, set(history))
    dur = {o: true_dur(o, assign[o]) for o in plan}
    real, _ = execute(inst, assign, seq, dur, win, fixed_start=history, now=0)
    for o, (m, s, e) in real.items():
        if s < now and o not in history:
            history[o] = s
    # planner's view
    est_win: dict[int, list] = {}
    down = []
    for e in events_so_far:
        if e.kind != "breakdown":
            continue
        if e.time + e.true_repair <= now:
            continue                                   # already repaired (observed)
        est_end = max(e.time + e.est_repair, now + max(1, e.est_repair // 4))
        down.append((e.machine, e.time, est_end))
        est_win.setdefault(e.machine, []).append((e.time, est_end))
    fixed = {}
    for o, s in history.items():
        m = assign[o]
        if real[o][2] <= now:
            fixed[o] = (m, s, real[o][2])
        else:
            # in progress: planner assumes nominal duration, known downtime estimate
            from .sim import run_with_windows
            _, e2, _ = run_with_windows(s, nominal_dur_fn(o, m), sorted(est_win.get(m, [])),
                                        inst.setup_time(m, o, o))
            fixed[o] = (m, s, max(e2, now + 1))
    remaining = [o for o in plan if o not in history]
    return State(now=now, remaining=remaining, fixed=fixed, down=down, base={}), real


def run_episode(inst0: Instance, init: Plan, C0: int, policy, sc: Scenario, seed: int,
                budget: float, workers: int = 8, record=None) -> dict:
    inst = copy.deepcopy(inst0)
    events = make_events(inst, C0, sc, seed)
    fac_keys = list(inst.ops()) + [(e.job.id, k) for e in events if e.job for k in range(len(e.job.ops))]
    fac = true_factors(inst, seed, sc.dur_noise, fac_keys)
    true_dur = lambda o, m: max(1, int(round(inst.options(o)[m] * fac[o])))
    nominal = lambda o, m: inst.options(o)[m]
    plan = dict(init)
    history: dict[OpKey, int] = {}
    seen = []
    agg = {k: 0 for k in ("reassigned", "resequenced", "changed", "near_changed", "start_shift")}
    solve_times, notices, decisions, free, incomplete = [], 0, 0, [], 0
    for ev in events:
        seen.append(ev)
        st, real = planner_state(inst, plan, history, ev.time, seen, true_dur, nominal)
        new_ops = []
        if ev.kind == "rush":
            inst.add_job(ev.job)
            new_ops = [(ev.job.id, k) for k in range(len(ev.job.ops))]
            st.remaining += new_ops
        elif not any(o in st.remaining and plan[o][0] == ev.machine for o in plan) and \
                not any(v[0] == ev.machine and v[2] > ev.time for v in st.fixed.values()):
            continue                                   # failure on an idle machine with no work left
        if not st.remaining:
            continue
        # base = what the floor currently believes (published plan, re-timed to reality)
        st.base = {o: plan[o] for o in st.remaining if o in plan}
        if record is not None:
            record(inst, st, new_ops, ev)
        dec = policy(inst, st, new_ops, budget, workers=workers, seed=0)
        if set(dec.plan) != set(st.remaining):
            # a policy must schedule every remaining op; otherwise ops would silently vanish
            # from the plan and the episode would end early with a fake low tardiness
            from .policies import Decision, rs_hint
            # mixing a partial plan with right-shift times could overlap, so use the whole
            # right-shift plan (complete and feasible by construction)
            dec = Decision(rs_hint(inst, st, new_ops), dec.solve_s, dec.n_free, dec.rounds,
                           {**dec.info, "incomplete_plan_replaced": True})
            incomplete += 1
        decisions += 1
        solve_times.append(dec.solve_s)
        free.append(dec.n_free / max(1, len(st.remaining)))
        cs = change_stats(inst, st.base, dec.plan, ev.time)
        for k in agg:
            agg[k] += cs[k]
        notices += cs["near_changed"] > 0
        newplan = {o: plan[o] if o not in history else (plan[o][0], history[o], plan[o][2]) for o in plan if o in history}
        newplan.update(dec.plan)
        plan = newplan
    # final real execution
    win: dict[int, list] = {}
    for e in events:
        if e.kind == "breakdown":
            win.setdefault(e.machine, []).append((e.time, e.time + e.true_repair))
    for v in win.values():
        v.sort()
    assign = {o: v[0] for o, v in plan.items()}
    seq = sequences_from({o: (plan[o][0], history.get(o, plan[o][1]), 0) for o in plan}, set(history))
    real, info = execute(inst, assign, seq, {o: true_dur(o, assign[o]) for o in plan}, win,
                         fixed_start=history, now=0)
    wt, tt, nl = weighted_tardiness(inst, real)
    n_jobs = len(inst.jobs)
    return {"w_tard": wt, "tard": tt, "tardy_jobs": nl, "otd_pct": 100.0 * (n_jobs - nl) / n_jobs,
            "makespan": max(e for _, _, e in real.values()), "setup_total": info["setup_total"],
            **agg, "notices": notices, "decisions": decisions, "incomplete_plans": incomplete,
            "solve_mean": float(np.mean(solve_times)) if solve_times else 0.0,
            "solve_p95": float(np.percentile(solve_times, 95)) if solve_times else 0.0,
            "free_frac": float(np.mean(free)) if free else 0.0}
