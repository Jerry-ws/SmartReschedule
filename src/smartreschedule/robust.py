"""Scenario-based robust repair (SAA + CP-SAT), "RARS".

All baselines plan with ONE point estimate of the repair time. RARS uses what a plant
knows from its maintenance history, the repair-time distribution (median and spread):

  1. candidate plans: the repair scope is re-optimised under several repair estimates
     (quantiles of the distribution, conditioned on the machine still being down now);
     each solve warm-starts from the previous candidate, sharing ONE per-event budget
  2. every candidate is EXECUTED by the shop-floor model under K sampled futures
     (true repair time ~ lognormal | still down now, processing times with noise)
  3. publish the candidate with the lowest sample-average cost
         E[weighted tardiness] + lam * pbar * changed
The execution model is the same earliest-start, fixed-order logic the floor uses, so a
plan is judged by what would actually happen, not by its planned times.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm

from .episode import change_stats
from .features import op_features, rule_scores
from .policies import Decision, ars, rs_hint
from .sim import execute, run_with_windows, sequences_from, weighted_tardiness
from .solver import State, solve


def _cond_quantile(med, sigma, elapsed, q):
    """q-quantile of lognormal(median=med, sigma) conditioned on X > elapsed."""
    if elapsed <= 0:
        return med * np.exp(sigma * norm.ppf(q))
    p0 = norm.cdf(np.log(max(elapsed, 1e-9) / med) / sigma)
    return med * np.exp(sigma * norm.ppf(p0 + q * (1 - p0)))


def _cond_sample(med, sigma, elapsed, rng, k):
    p0 = norm.cdf(np.log(max(elapsed, 1e-9) / med) / sigma) if elapsed > 0 else 0.0
    u = p0 + rng.random(k) * (1 - p0)
    return med * np.exp(sigma * norm.ppf(np.clip(u, 1e-9, 1 - 1e-9)))


def simulate(inst, st: State, plan, windows, factors):
    """Execute fixed ops + plan under given down windows and duration factors."""
    full = {**st.fixed, **plan}
    assign = {o: v[0] for o, v in full.items()}
    seq = sequences_from(full, set(st.fixed))
    dur = {o: max(1, int(round(inst.options(o)[assign[o]] * factors.get(o, 1.0)))) for o in plan}
    for o, (m, s, e) in st.fixed.items():
        dur[o] = max(1, e - s)
    real, _ = execute(inst, assign, seq, dur, windows, fixed_start={o: v[1] for o, v in st.fixed.items()},
                      now=st.now, fixed_end={o: v[2] for o, v in st.fixed.items()})
    return weighted_tardiness(inst, real)[0]


def rars(lam=0.3, sigma=0.5, dur_noise=0.10, quantiles=(0.5, 0.75, 0.9), K=20, name="rars"):
    base_ars = ars(rule_scores, theta=0.5, name="ars_inner")

    def pol(inst, st, new_ops, budget, workers=8, seed=0, **_):
        t0 = time.perf_counter()
        rng = np.random.default_rng(1_000_003 * (st.now + 1) + len(st.remaining))
        pbar = inst.mean_p()
        # currently-down machines: (machine, start, estimated end) -> median repair = est - start
        cur_down = [(m, s, e) for m, s, e in st.down if s <= st.now < e]
        # sampled futures (shared by all candidates: common random numbers)
        futures = []
        for _ in range(K):
            win = {}
            for m, s, e in cur_down:
                med = max(1.0, e - s)
                true = float(_cond_sample(med, sigma, st.now - s, rng, 1)[0])
                win.setdefault(m, []).append((s, int(round(s + true))))
            for m, s, e in st.down:
                if not (s <= st.now < e):
                    win.setdefault(m, []).append((s, e))
            fac = {o: float(np.exp(rng.normal(0, dur_noise))) for o in st.remaining}
            futures.append(({m: sorted(v) for m, v in win.items()}, fac))
        cands, b = [], budget / len(quantiles)
        prev = None
        for q in quantiles:
            down_q = []
            for m, s, e in st.down:
                if s <= st.now < e:
                    med = max(1.0, e - s)
                    down_q.append((m, s, int(round(s + max(st.now - s + 1, _cond_quantile(med, sigma, st.now - s, q))))))
                else:
                    down_q.append((m, s, e))
            stq = State(now=st.now, remaining=list(st.remaining), fixed=st.fixed, down=down_q, base=st.base)
            # the in-progress op on a down machine ends later under a longer estimate
            fixed_q = {}
            for o, (m, s, e) in st.fixed.items():
                dq = [x for x in down_q if x[0] == m and x[1] <= st.now < x[2]]
                if dq and e > st.now:
                    old = [x for x in st.down if x[0] == m and x[1] <= st.now < x[2]][0]
                    e = e + (dq[0][2] - old[2])
                fixed_q[o] = (m, s, e)
            stq.fixed = fixed_q
            d = base_ars(inst, stq, new_ops, b, workers=workers, seed=seed)
            if d.plan:
                cands.append((q, d.plan))
        if not cands:
            return Decision(rs_hint(inst, st, new_ops), time.perf_counter() - t0, 0)
        best = None
        for q, plan in cands:
            ch = change_stats(inst, st.base, plan, st.now)["changed"]
            ET = np.mean([simulate(inst, st, plan, w, f) for w, f in futures])
            c = ET + lam * pbar * ch
            if best is None or c < best[0]:
                best = (c, q, plan, ET, ch)
        return Decision(best[2], time.perf_counter() - t0, 0, len(cands),
                        {"q": best[1], "ET": best[3], "chg": best[4]})
    pol.__name__ = name
    return pol
