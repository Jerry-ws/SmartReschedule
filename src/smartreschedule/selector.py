"""Event-level learned rescheduling (ELS).

Instead of predicting, operation by operation, which ops "should change" (noisy labels:
many optimal plans exist), we predict, once per disruption, WHICH REPAIR ACTION to run.
Labels are measured outcomes: every action is actually solved on the same state and its
projected weighted tardiness and number of changed operations are recorded. A cost-
sensitive model then picks the action with the lowest predicted cost

    cost_a = T_a + lam * pbar * changed_a          (T: weighted tardiness, time units)

Action portfolio (all use the same per-event budget):
    keep        right shift: no machine / order change
    ars         rule-based adaptive repair scope (with growth)
    mu0.5..mu4  match-up window k x (2 x downtime + 1 shift), hard scope
    soft1       window k=1 as a SOFT scope: outside ops may change at 10x cost
    full        everything free, tardiness + 0.3 x stability
"""
from __future__ import annotations

import time

import numpy as np

from .features import FEATURES, op_features, rule_scores
from .instance import Instance
from .policies import Decision, _cp, _fallback, ars, rightshift, weighted
from .sim import weighted_tardiness
from .solver import State


def window_scope(inst, st, new_ops, k):
    dlen = max([e - st.now for m, s, e in st.down if s <= st.now < e] + [0])
    W = st.now + k * (2 * dlen + inst.shift_len)
    return {o for o in st.remaining if o not in st.base or st.base[o][1] < W} | set(new_ops)


def mu(k, lam=0.1):
    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        scope = window_scope(inst, st, new_ops, k)
        r = _cp(inst, st, budget, workers, seed, scope=scope, lam=lam)
        return _fallback(inst, st, r, t0, len(scope))
    return pol


def soft(k, mult=10.0, lam=0.3):
    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        scope = window_scope(inst, st, new_ops, k)
        r = _cp(inst, st, budget, workers, seed, scope=None, lam=lam, soft_scope=scope, soft_mult=mult)
        return _fallback(inst, st, r, t0, len(scope))
    return pol


ACTIONS = {
    "keep": rightshift,
    "ars": ars(rule_scores, theta=0.5, name="ars_rule"),
    "mu0.5": mu(0.5), "mu1": mu(1.0), "mu2": mu(2.0), "mu4": mu(4.0),
    "soft1": soft(1.0),
    "full": weighted(0.3),
}
ACTION_NAMES = list(ACTIONS)

EVENT_FEATURES = (
    ["n_remaining", "n_machines", "flex", "now_frac", "rush", "down_len", "n_down",
     "rs_tard_w", "rs_late_frac", "rs_delay_mean", "rs_delay_max", "slack_min", "slack_mean",
     "share_on_down", "share_overlap", "rule_scope_frac", "win1_frac", "win2_frac",
     "load_down_m", "alt_cap"]
    + [f"mean_{f}" for f in FEATURES] + [f"max_{f}" for f in FEATURES]
)


def event_features(inst: Instance, st: State, new_ops, C0: int) -> np.ndarray:
    rem, X, proj = op_features(inst, st, set(new_ops))
    pbar = inst.mean_p()
    n = max(1, len(st.remaining))
    if len(rem) == 0:
        X = np.zeros((1, len(FEATURES)))
    f = {nm: X[:, i] for i, nm in enumerate(FEATURES)}
    down_m = {m for m, s, e in st.down if s <= st.now < e}
    dlen = max([e - st.now for m, s, e in st.down if s <= st.now < e] + [0])
    wt, _, nl = weighted_tardiness(inst, proj)
    base_wt, _, _ = weighted_tardiness(inst, {**st.fixed, **st.base})
    jobs = {o[0] for o in st.remaining}
    flex = np.mean([len(inst.options(o)) for o in st.remaining]) if st.remaining else 0
    load_down = sum(inst.options(o).get(st.base[o][0], 0) for o in rem if st.base[o][0] in down_m)
    alt = sum(1 for o in rem if st.base[o][0] in down_m and len(inst.options(o)) > 1)
    rs = rule_scores(rem, X) if len(rem) else np.zeros(1)
    w1 = len(window_scope(inst, st, [], 1.0)) / n
    w2 = len(window_scope(inst, st, [], 2.0)) / n
    v = [len(st.remaining), inst.n_machines, flex, st.now / max(1, C0), float(bool(new_ops)),
         dlen / pbar, len(down_m), (wt - base_wt) / pbar / max(1, len(jobs)), nl / max(1, len(inst.jobs)),
         float(f["rs_delay"].mean()), float(f["rs_delay"].max()), float(f["job_slack_base"].min()),
         float(f["job_slack_base"].mean()), float(f["on_down_machine"].mean()), float(f["overlaps_down"].mean()),
         float(rs.mean()), w1, w2, load_down / pbar, alt / max(1, len(rem))]
    v += list(X.mean(0)) + list(X.max(0))
    return np.asarray(v, dtype=float)


def evaluate_actions(inst, st, new_ops, budget, workers=4, names=None):
    """Run every action on the same state; return {action: (T, changed, near, plan, secs)}."""
    from .episode import change_stats
    out = {}
    for a in names or ACTION_NAMES:
        st2 = State(now=st.now, remaining=list(st.remaining), fixed=st.fixed, down=st.down, base=st.base)
        d = ACTIONS[a](inst, st2, new_ops, budget, workers=workers)
        T = weighted_tardiness(inst, {**st.fixed, **d.plan})[0]
        cs = change_stats(inst, st.base, d.plan, st.now)
        out[a] = (T, cs["changed"], cs["near_changed"], d.plan, d.solve_s)
    return out


class Selector:
    """Cost-sensitive action selector: one regressor per action predicts the action's
    REGRET (cost minus the best action's cost on that event, normalised); pick argmin."""

    def __init__(self, models: dict, lam: float, actions: list):
        self.models, self.lam, self.actions = models, lam, actions

    def choose(self, x: np.ndarray) -> str:
        pred = {a: float(self.models[a].predict(x[None, :])[0]) for a in self.actions}
        return min(pred, key=pred.get)


class ClassSel:
    """Cost-sensitive classifier variant (predicts the best action directly)."""

    def __init__(self, clf, actions, lam=0.5):
        self.clf, self.actions, self.lam = clf, actions, lam

    def choose(self, x: np.ndarray) -> str:
        return self.actions[int(self.clf.predict(x[None, :])[0])]


def els_policy(selector: Selector, C0_of):
    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        x = event_features(inst, st, new_ops, C0_of(inst))
        a = selector.choose(x)
        d = ACTIONS[a](inst, st, new_ops, budget, workers=workers, seed=seed)
        d.info["action"] = a
        d.solve_s = time.perf_counter() - t0
        return d
    pol.__name__ = "els"
    return pol


def ranked(selector, x: np.ndarray, k: int) -> list:
    """Top-k actions by the selector (classifier: by probability, regressor: by regret)."""
    if isinstance(selector, ClassSel):
        clf = selector.clf
        p = np.zeros(len(selector.actions))
        p[clf.classes_] = clf.predict_proba(x[None, :])[0]
        order = np.argsort(-p)
    else:
        pred = np.array([float(selector.models[a].predict(x[None, :])[0]) for a in selector.actions])
        order = np.argsort(pred)
    return [selector.actions[i] for i in order[:k]]


def els_verify_policy(selector, C0_of, k=1, guard="ars"):
    """Predict-then-verify: solve the selector's top-k actions plus the guard action,
    splitting the SAME per-event budget between them, and publish the one with the lowest
    measured cost T + lam * pbar * changed. One-step it is never worse than the guard."""
    from .episode import change_stats

    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        x = event_features(inst, st, new_ops, C0_of(inst))
        cand = ranked(selector, x, k)
        if guard and guard not in cand:
            cand.append(guard)
        b = budget / len(cand)
        best, info = None, {}
        pbar = inst.mean_p()
        for a in cand:
            st2 = State(now=st.now, remaining=list(st.remaining), fixed=st.fixed, down=st.down, base=st.base)
            d = ACTIONS[a](inst, st2, new_ops, b, workers=workers, seed=seed)
            T = weighted_tardiness(inst, {**st.fixed, **d.plan})[0]
            c = T + selector.lam * pbar * change_stats(inst, st.base, d.plan, st.now)["changed"]
            info[a] = c
            if best is None or c < best[0]:
                best = (c, a, d)
        d = best[2]
        d.info = {"action": best[1], "cands": info}
        d.solve_s = time.perf_counter() - t0
        return d
    pol.__name__ = f"els_v{k}"
    return pol


def oracle_policy(lam: float):
    """Upper bound (not deployable: runs every action, K x budget)."""
    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        res = evaluate_actions(inst, st, new_ops, budget, workers)
        pbar = inst.mean_p()
        a = min(res, key=lambda k: res[k][0] + lam * pbar * res[k][1])
        return Decision(res[a][3], time.perf_counter() - t0, 0, info={"action": a})
    pol.__name__ = "oracle"
    return pol
