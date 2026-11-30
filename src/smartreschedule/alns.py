"""SA-ALNS: stability-aware adaptive large neighbourhood search with CP-SAT repair.

Within ONE per-event time budget (same as every baseline):

  incumbent  <- right-shift plan (feasible, zero changes)
  repeat until the budget is spent:
      pick a destroy operator by roulette over adaptive weights        (ALNS)
      skip operator/parameter pairs that recently failed               (tabu memory)
      destroy  = set of ops that may change; all other ops keep the
                 INCUMBENT's machine and order (re-timing allowed)
      repair   = CP-SAT on that neighbourhood, warm-started from the incumbent
      accept   if cost improves, or with Metropolis probability        (simulated annealing)
      reward the operator (new best > improved > accepted)
  publish the best plan found

cost = weighted tardiness + lam * pbar * (#ops whose machine or machine-predecessor
differs from the PUBLISHED plan), so changes are always counted against what the floor
already received, not against intermediate incumbents.

Destroy operators
  rule     the transparent repair scope of ARS (disrupted machine, jobs turning late, ...)
  window   every op starting before now + k x (2 x downtime + shift), k in {0.5, 1, 2}
  late     all remaining ops of the most tardy jobs in the incumbent + ops on their machines
  machine  ops of the busiest machines inside the disruption window
  random   random 25 % of the ops inside the 2x window
  learned  top-q ops by the operation-level classifier (if a model is given)
"""
from __future__ import annotations

import math
import random
import time

import numpy as np

from .episode import change_stats
from .features import op_features, rule_scores
from .policies import Decision, rs_hint
from .sim import weighted_tardiness
from .solver import solve


def alns(lam=0.3, op_model=None, repair_frac=0.25, t0_temp=0.02, cooling=0.85, seed=0, name="alns",
         ops=("rule", "window", "late", "machine", "random", "learned")):
    def pol(inst, st, new_ops, budget, workers=8, seed_=0, **_):
        t_start = time.perf_counter()
        rng = random.Random(seed * 7919 + st.now)
        pbar = inst.mean_p()
        rem, X, _ = op_features(inst, st, set(new_ops))
        rule = {o for o, v in zip(rem, rule_scores(rem, X)) if v >= 0.5} if len(rem) else set()
        learned = None
        if op_model is not None and len(rem):
            sc = op_model.predict_proba(X)[:, 1]
            learned = [o for _, o in sorted(zip(-sc, rem))]
        dlen = max([e - st.now for m, s, e in st.down if s <= st.now < e] + [0])
        horizon = 2 * dlen + inst.shift_len

        def cost(plan):
            T = weighted_tardiness(inst, {**st.fixed, **plan})[0]
            ch = change_stats(inst, st.base, plan, st.now)["changed"]
            return T + lam * pbar * ch, T, ch

        cur = rs_hint(inst, st, new_ops)
        c_cur = cost(cur)
        best, c_best = cur, c_cur
        active = [o for o in ops if o != "learned" or learned is not None]
        weight = {o: 1.0 for o in active}
        tabu: dict = {}
        it, temp = 0, t0_temp * max(1.0, c_cur[0])
        hist = []
        while True:
            left = budget - (time.perf_counter() - t_start)
            if left <= 0.05:
                break
            it += 1
            # ---- choose operator (first iteration: rule scope, the strongest single move)
            cands = [o for o in active if tabu.get(o, 0) < it]
            if not cands:
                cands, tabu = active, {}
            if it == 1 and "rule" in active:
                op = "rule"
            else:
                tot = sum(weight[o] for o in cands)
                r, acc = rng.random() * tot, 0.0
                op = cands[-1]
                for o in cands:
                    acc += weight[o]
                    if r <= acc:
                        op = o
                        break
            # ---- destroy
            if op == "rule":
                scope = set(rule)
            elif op == "window":
                k = rng.choice([0.5, 1.0, 2.0])
                W = st.now + k * horizon
                scope = {o for o in st.remaining if cur[o][1] < W}
            elif op == "late":
                late = sorted(((cur[(j.id, len(j.ops) - 1)][2] - j.due) * j.weight, j.id) for j in inst.jobs
                              if (j.id, len(j.ops) - 1) in cur)
                top = {jid for v, jid in late[-max(1, len(late) // 5):] if v > 0}
                mach = {cur[o][0] for o in cur if o[0] in top}
                W = st.now + 2 * horizon
                scope = {o for o in st.remaining if o[0] in top or (cur[o][0] in mach and cur[o][1] < W)}
            elif op == "machine":
                W = st.now + 2 * horizon
                load: dict = {}
                for o in st.remaining:
                    m, s, e = cur[o]
                    if s < W:
                        load[m] = load.get(m, 0) + (e - s)
                top = sorted(load, key=load.get)[-2:]
                scope = {o for o in st.remaining if cur[o][0] in top and cur[o][1] < W}
                # let their alternatives take work too
                alt = {m for o in scope for m in inst.options(o)}
                scope |= {o for o in st.remaining if cur[o][0] in alt and cur[o][1] < st.now + horizon}
            elif op == "random":
                W = st.now + 2 * horizon
                pool = [o for o in st.remaining if cur[o][1] < W]
                scope = set(rng.sample(pool, max(1, len(pool) // 4))) if pool else set()
            else:  # learned
                q = rng.choice([0.2, 0.35, 0.5])
                scope = set(learned[: max(1, int(q * len(learned)))])
            scope |= set(new_ops)
            if not scope:
                tabu[op] = it + 2
                continue
            # ---- repair (warm start from the incumbent; frozen ops keep the incumbent)
            b = max(0.05, min(left, budget * repair_frac))
            r = solve(inst, st, scope=scope, lam=lam, time_limit=b, workers=workers, seed=seed_,
                      hint=cur, anchor=cur)
            if not r.plan:
                tabu[op] = it + 2
                weight[op] = max(0.1, 0.8 * weight[op])
                continue
            c_new = cost(r.plan)
            reward = 0.0
            if c_new[0] < c_best[0] - 1e-9:
                best, c_best, reward = r.plan, c_new, 3.0
            if c_new[0] < c_cur[0] - 1e-9:
                cur, c_cur, reward = r.plan, c_new, max(reward, 2.0)
            elif temp > 0 and rng.random() < math.exp(-(c_new[0] - c_cur[0]) / temp):
                cur, c_cur, reward = r.plan, c_new, max(reward, 0.5)
            else:
                tabu[op] = it + 2
            weight[op] = 0.7 * weight[op] + 0.3 * max(reward, 0.1)
            temp *= cooling
            hist.append((op, len(scope), round(c_new[0], 1), round(c_best[0], 1)))
        return Decision(best, time.perf_counter() - t_start, len(rule), it,
                        {"hist": hist, "weights": weight})
    pol.__name__ = name
    return pol
