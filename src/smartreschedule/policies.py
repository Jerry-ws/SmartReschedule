"""Rescheduling policies. Each policy maps (instance, planner state) -> plan for the
remaining operations, within a per-event solver budget.

Baselines
---------
  rightshift   keep every machine and order, insert new (rush) ops only
  full         re-optimise everything for weighted tardiness (stability only as tie-break)
  weighted_lX  re-optimise everything for  tardiness + X * stability
  matchup      free only ops planned inside the disruption horizon, then match the old plan
  lex          two-stage: best tardiness, then fewest changes at that tardiness (2x budget;
               also used to create training labels)
Proposed (ARS, adaptive repair scope)
-------------------------------------
  ars_rule     scope from a transparent rule, CP-SAT repairs only the scope, scope grows
               around jobs that remain late
  ars_ml       same, but the scope comes from a learned classifier
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .features import op_features, projection, rule_scores
from .sim import dispatch
from .instance import Instance, OpKey
from .solver import Plan, SolveResult, State, solve


@dataclass
class Decision:
    plan: Plan
    solve_s: float
    n_free: int
    rounds: int = 1
    info: dict = field(default_factory=dict)


def rs_hint(inst, st, new_ops) -> Plan:
    """Feasible starting plan: published machines and order re-timed (right shift), new
    ops appended by the dispatching rule. Every policy starts from it, so none can return
    a plan worse than "keep the structure" just because the search ran out of time."""
    proj = projection(inst, st)
    plan = {o: proj[o] for o in st.remaining if o in proj}
    new = [o for o in st.remaining if o not in plan]
    if new:
        plan.update(dispatch(inst, new, proj, st.now, st.down))
    return plan


def _cp(inst, st, budget, workers, seed, hint=None, **kw) -> SolveResult:
    if hint is None:
        hint = getattr(st, "_rs_hint", None)
        if hint is None:
            hint = st._rs_hint = rs_hint(inst, st, [o for o in st.remaining if o not in st.base])
    return solve(inst, st, time_limit=budget, workers=workers, seed=seed, hint=hint, **kw)


def model_window_end(inst, st, k):
    dlen = max([e - st.now for m, s, e in st.down if s <= st.now < e] + [0])
    return st.now + k * (2 * dlen + inst.shift_len)


def _cpw(inst, st, budget, workers, seed, k, hint=None, **kw) -> SolveResult:
    """Windowed CP (see solver.solve_windowed): model only the next k disruption horizons."""
    from .solver import solve_windowed
    base_hint = getattr(st, "_rs_hint", None)
    if base_hint is None:
        base_hint = st._rs_hint = rs_hint(inst, st, [o for o in st.remaining if o not in st.base])
    anchor = kw.pop("anchor", None) or base_hint
    r = solve_windowed(inst, st, model_window_end(inst, st, k), anchor=anchor,
                       hint=hint or base_hint, time_limit=budget, workers=workers, seed=seed, **kw)
    # boundary guard: the in-window model cannot see queues it pushes beyond the window,
    # so judge the completed plan by its projected tardiness and keep the better one
    from .sim import weighted_tardiness
    ref = hint or base_hint
    t_ref = weighted_tardiness(inst, {**st.fixed, **ref})[0]
    if not r.plan or weighted_tardiness(inst, {**st.fixed, **r.plan})[0] > t_ref:
        return SolveResult(dict(ref), "GUARD", t_ref, 0.0, r.wall, r.n_free)
    return r


def _fallback(inst, st, res, t0, n_free):
    if res.plan:
        return Decision(res.plan, time.perf_counter() - t0, n_free)
    # solver found nothing in budget: keep the published structure
    r = _cp(inst, st, 2.0, 4, 0, scope=set(o for o in st.remaining if o not in st.base), lam=0.01)
    plan = r.plan
    if not plan or set(plan) != set(st.remaining):
        # even the keep-structure model found nothing in time: publish the right-shift plan
        # (always complete and feasible) instead of an empty or partial plan
        plan = rs_hint(inst, st, [o for o in st.remaining if o not in st.base])
    return Decision(plan, time.perf_counter() - t0, n_free, info={"fallback": True})


def rightshift(inst, st, new_ops, budget, workers=8, seed=0, **_):
    t0 = time.perf_counter()
    scope = set(new_ops)
    r = _cp(inst, st, budget, workers, seed, scope=scope, lam=0.01)
    return _fallback(inst, st, r, t0, len(scope))


def weighted(lam):
    def pol(inst, st, new_ops, budget, workers=8, seed=0, locked=frozenset(), **_):
        t0 = time.perf_counter()
        # locked ops (committed on the floor) keep their machine and order
        scope = None if not locked else {o for o in st.remaining if o not in locked} | set(new_ops)
        r = _cp(inst, st, budget, workers, seed, scope=scope, lam=lam, pinned=set(locked) or None)
        return _fallback(inst, st, r, t0, len(st.remaining))
    pol.__name__ = f"weighted_l{lam}"
    return pol


def matchup(inst, st, new_ops, budget, workers=8, seed=0, **_):
    t0 = time.perf_counter()
    dlen = max([e - st.now for m, s, e in st.down if s <= st.now < e] + [0])
    W = st.now + 2 * dlen + inst.shift_len
    scope = {o for o in st.remaining if o not in st.base or st.base[o][1] < W}
    r = _cp(inst, st, budget, workers, seed, scope=scope, lam=0.1)
    return _fallback(inst, st, r, t0, len(scope))


def lex(inst, st, new_ops, budget, workers=8, seed=0, slack=0.0, **_):
    t0 = time.perf_counter()
    r1 = _cp(inst, st, budget, workers, seed, scope=None, lam=0.01)
    if not r1.plan:
        return _fallback(inst, st, r1, t0, len(st.remaining))
    cap = int(np.floor(r1.tard * (1 + slack)))
    r2 = _cp(inst, st, budget, workers, seed, scope=None, mode="stab", tard_cap=cap, hint=r1.plan)
    plan = r2.plan or r1.plan
    return Decision(plan, time.perf_counter() - t0, len(st.remaining), 2, {"tard_star": r1.tard})


def matchup_window(inst, st):
    dlen = max([e - st.now for m, s, e in st.down if s <= st.now < e] + [0])
    return st.now + 2 * dlen + inst.shift_len


def ars(score_fn, theta=0.5, lam_in=0.3, max_rounds=3, grow=0.25, name="ars", select="threshold",
        q=0.4, window=False, model_window=None):
    """Adaptive repair scope.

    1. score every remaining op; scope = ops with score >= theta, plus new (rush) ops
    2. CP-SAT re-optimises only the scope (others keep machine + order, may be re-timed,
       earlier or later); ops in `locked` never enter the scope
    3. while jobs are still late and budget remains: add the best-scored out-of-scope ops
       of the late jobs and of the machines those jobs use, warm-start from the last plan
    """
    def pol(inst, st, new_ops, budget, workers=8, seed=0, locked=frozenset(), **_):
        t0 = time.perf_counter()
        rem, X, proj = op_features(inst, st, set(new_ops))
        sc = score_fn(rem, X) if len(rem) else np.zeros(0)
        score = dict(zip(rem, sc))
        cand = rem
        if window:                       # learned match-up: prune the disruption window
            W = matchup_window(inst, st)
            cand = [o for o in rem if st.base[o][1] < W]
        if select == "topq":
            k = int(round(q * len(rem)))
            scope = set(sorted(cand, key=lambda o: -score[o])[:k])
        else:
            scope = {o for o in cand if score[o] >= theta}
        scope -= set(locked)             # hard: locked ops never enter the repair scope
        scope |= set(new_ops)
        b0 = budget * 0.5
        cp = _cp if model_window is None else (lambda *a, **k: _cpw(*a, model_window, **k))
        r = cp(inst, st, b0, workers, seed, scope=scope, lam=lam_in, pinned=set(locked) or None)
        best, rounds, used = r, 1, b0
        hist = [(len(scope), r.tard)]
        while best.plan and best.tard > 0 and rounds < max_rounds and used < budget - 1e-9:
            late_jobs = {j.id for j in inst.jobs if (j.id, len(j.ops) - 1) in best.plan
                         and best.plan[(j.id, len(j.ops) - 1)][2] > j.due}
            mach = {best.plan[o][0] for o in best.plan if o[0] in late_jobs}
            horizon = max(best.plan[o][2] for o in best.plan if o[0] in late_jobs) if late_jobs else st.now
            cand = [o for o in rem if o not in scope and o not in locked and (o[0] in late_jobs or
                    (st.base[o][0] in mach and st.base[o][1] < horizon))]
            if not cand:
                break
            cand.sort(key=lambda o: -score[o])
            k = max(5, int(grow * max(len(scope), 1)))
            scope = scope | set(cand[:k])
            b = min(budget * 0.25, budget - used)
            r2 = cp(inst, st, b, workers, seed, scope=scope, lam=lam_in, hint=best.plan, pinned=set(locked) or None)
            used += b
            rounds += 1
            hist.append((len(scope), r2.tard))
            if r2.plan and r2.tard < best.tard:
                improve = (best.tard - r2.tard) / max(1, best.tard)
                best = r2
                if improve < 0.01:
                    break
            else:
                break
        if not best.plan:
            return _fallback(inst, st, best, t0, len(scope))
        return Decision(best.plan, time.perf_counter() - t0, len(scope), rounds, {"scope_hist": hist})
    pol.__name__ = name
    return pol


def windowed(k, lam, scope_k=None, name="w"):
    """Window-only (scope_k None: everything in the model window is free) or windowed
    match-up (scope = ops before now + scope_k horizons)."""
    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        scope = None
        if scope_k is not None:
            W = model_window_end(inst, st, scope_k)
            scope = {o for o in st.remaining if o not in st.base or st.base[o][1] < W} | set(new_ops)
        r = _cpw(inst, st, budget, workers, seed, k, scope=scope, lam=lam)
        return _fallback(inst, st, r, t0, len(scope) if scope is not None else len(st.remaining))
    pol.__name__ = name
    return pol


def make_policies(model=None, theta_ml=0.5):
    from .repair_search import repair_search

    P = {
        "rightshift": rightshift,
        "full": weighted(0.01),
        "weighted_l0.1": weighted(0.1),
        "weighted_l0.3": weighted(0.3),
        "weighted_l1": weighted(1.0),
        "weighted_l3": weighted(3.0),
        "matchup": matchup,
        "lex": lex,
        "ars_rule": ars(rule_scores, theta=0.5, name="ars_rule"),
        # windowed (rolling-horizon) variants for large plants
        "ars_w": ars(rule_scores, theta=0.5, name="ars_w", model_window=0.75),
        "ars_w05": ars(rule_scores, theta=0.5, name="ars_w05", model_window=0.5),
        "ars_w1": ars(rule_scores, theta=0.5, name="ars_w1", model_window=1.0),
        "full_w": windowed(0.75, 0.01, name="full_w"),
        "matchup_w": windowed(0.75, 0.1, scope_k=0.5, name="matchup_w"),
        # Experimental execution-scored policies; published policies above are unchanged.
        "repair_ls": repair_search(name="repair_ls"),
        "repair_hybrid": repair_search(cp_fraction=0.5, name="repair_hybrid"),
        "repair_ls_tard": repair_search(lam=0.0, name="repair_ls_tard"),
    }
    if model is not None:
        f = lambda rem, X: model.predict_proba(X)[:, 1]
        P["ars_ml"] = ars(f, theta=theta_ml, name="ars_ml")
        for qq in (0.2, 0.3, 0.4):
            P[f"ars_ml_q{int(qq * 100)}"] = ars(f, select="topq", q=qq, name=f"ars_ml_q{int(qq * 100)}")
        for th in (0.3, 0.5, 0.7):
            P[f"ars_ml_win{int(th * 10)}"] = ars(f, theta=th, window=True, name=f"ars_ml_win{int(th * 10)}")
    return P
