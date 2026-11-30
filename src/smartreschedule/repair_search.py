"""Execution-scored insertion search for disruption repair (experimental).

Candidates change machine assignment and/or insert one operation elsewhere in a
machine queue. Every candidate is executed with NOMINAL durations and OBSERVED
repair estimates; no true durations, future events, or true repair times are read.
The score uses the same predecessor-change definition as the episode metrics,
with an explicit multiplier for changes inside the next shift.

This is an additional policy, not a replacement for the published ARS/ELS results.
"""
from __future__ import annotations

import random
import time

from .episode import change_stats
from .policies import Decision, rs_hint
from .sim import execute, sequences_from, weighted_tardiness


def repair_search(lam=0.1, near_mult=4.0, cp_fraction=0.0, name="repair_search"):
    if lam < 0 or near_mult < 0 or not 0 <= cp_fraction < 1:
        raise ValueError("invalid repair-search parameters")

    def policy(inst, st, new_ops, budget, workers=4, seed=0, locked=frozenset(), **_):
        started = time.perf_counter()
        deadline = started + max(0.0, budget)
        rng = random.Random(seed * 1000003 + st.now)
        jobs, remaining = inst.job, set(st.remaining)
        options = {o: dict(jobs[o[0]].ops[o[1]]) for o in remaining}
        windows = {}
        for mm, s, e in st.down:
            windows.setdefault(mm, []).append((s, e))
        windows = {mm: sorted(v) for mm, v in windows.items()}
        fixed_start = {o: v[1] for o, v in st.fixed.items()}
        fixed_end = {o: v[2] for o, v in st.fixed.items()}
        pbar = inst.mean_p()
        evaluations, cycles, accepted = 0, 0, 0

        def evaluate(assign, queues):
            nonlocal evaluations, cycles
            durations = {o: options[o][assign[o]] for o in remaining}
            durations.update({o: max(1, e - s) for o, (_, s, e) in st.fixed.items()})
            evaluations += 1
            try:
                real, _ = execute(inst, assign, queues, durations, windows,
                                  fixed_start=fixed_start, fixed_end=fixed_end, now=st.now)
            except RuntimeError:  # a machine insertion can introduce a job/machine cycle
                cycles += 1
                return None
            plan = {o: real[o] for o in st.remaining}
            cs = change_stats(inst, st.base, plan, st.now)
            if set(locked) & cs["changed_set"]:
                return None
            tard = weighted_tardiness(inst, real)[0]
            stability = cs["changed"] + (near_mult - 1) * cs["near_changed"]
            score = (tard + lam * pbar * stability, tard, cs["near_changed"], cs["changed"])
            return score, plan, real

        initial = rs_hint(inst, st, new_ops)
        full = {**st.fixed, **initial}
        assignment = {o: v[0] for o, v in full.items()}
        queues = sequences_from(full, set(st.fixed))
        best = evaluate(assignment, queues)
        if best is None:
            raise ValueError("right-shift starting plan violates locked operations")
        start_score = best[0]

        # Optional CP warm start shares this policy's wall-clock budget. It is
        # judged by the SAME execution score before replacing the right-shift plan.
        if cp_fraction and time.perf_counter() < deadline:
            from .solver import solve
            from .features import op_features, rule_scores
            rem, X, _ = op_features(inst, st, set(new_ops))
            scope = {o for o, v in zip(rem, rule_scores(rem, X)) if v >= 0.5}
            scope = (scope - set(locked)) | set(new_ops)
            allowance = min(budget * cp_fraction, max(0, deadline - time.perf_counter()))
            if allowance > 0.01:
                result = solve(inst, st, scope=scope, lam=lam, time_limit=allowance,
                               workers=workers, seed=seed, hint=initial, pinned=set(locked) or None)
                if result.plan:
                    candidate = {**st.fixed, **result.plan}
                    aa = {o: v[0] for o, v in candidate.items()}
                    qq = sequences_from(candidate, set(st.fixed))
                    evaluated = evaluate(aa, qq)
                    if evaluated is not None and evaluated[0] < best[0]:
                        best, assignment, queues = evaluated, aa, qq

        current = best
        seen = set()
        rounds = 0
        while remaining and time.perf_counter() < deadline:
            rounds += 1
            real = current[2]
            predecessors = {}
            for seq in queues.values():
                predecessors.update(zip(seq[1:], seq[:-1]))
            # Trace both tight job and machine arcs backwards from late jobs.
            # This includes upstream blocking work, not just the late job itself.
            roots = sorted((j for j in inst.jobs if (j.id, len(j.ops) - 1) in real),
                           key=lambda j: -j.weight * max(0, real[j.id, len(j.ops) - 1][2] - j.due))
            critical, priority = set(), []
            for job in roots:
                last = (job.id, len(job.ops) - 1)
                if real[last][2] <= job.due:
                    continue
                stack = [last]
                while stack:
                    o = stack.pop()
                    if o not in remaining or o in critical:
                        continue
                    critical.add(o)
                    priority.append(o)
                    mm, s, _ = real[o]
                    a = predecessors.get(o)
                    if a in remaining and s <= real[a][2] + inst.setup_time(mm, a, o) + 1:
                        stack.append(a)
                    b = (o[0], o[1] - 1)
                    if b in remaining and s <= real[b][2] + inst.lag + 1:
                        stack.append(b)
            # Diversification is allowed to touch noncritical blocking work too.
            other = sorted(remaining - critical)
            rng.shuffle(other)
            priority += other
            improved = False
            for o in priority:
                if o in locked or time.perf_counter() >= deadline:
                    continue
                old_m = assignment[o]
                job_prev = (o[0], o[1] - 1)
                ready = max(st.now, jobs[o[0]].release,
                            real[job_prev][2] + inst.lag if job_prev in real else 0)
                machines = sorted(options[o], key=lambda mm: (mm != old_m, options[o][mm], mm))
                for mm in machines:
                    pool = [q for q in queues.get(mm, []) if q != o]
                    first = sum(q in st.fixed for q in pool)
                    # Try insertions around readiness first, then the rest. No
                    # fixed/in-progress operation is ever removed or overtaken.
                    positions = sorted(range(first, len(pool) + 1), key=lambda k: (
                        abs((real[pool[k]][1] if k < len(pool) else max(
                            ready, real[pool[-1]][2] if pool else ready)) - ready), k))
                    for pos in positions:
                        if time.perf_counter() >= deadline:
                            break
                        qq = {m: list(v) for m, v in queues.items()}
                        qq[old_m].remove(o)
                        qq.setdefault(mm, []).insert(pos, o)
                        key = tuple((m, tuple(v)) for m, v in sorted(qq.items()))
                        if key in seen:
                            continue
                        seen.add(key)
                        aa = dict(assignment)
                        aa[o] = mm
                        candidate = evaluate(aa, qq)
                        if candidate is not None and candidate[0] < current[0]:
                            current, assignment, queues = candidate, aa, qq
                            accepted += 1
                            improved = True
                            if current[0] < best[0]:
                                best = current
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break
        return Decision(best[1], time.perf_counter() - started, len(remaining), rounds,
                        {"evaluations": evaluations, "cyclic_candidates": cycles, "accepted": accepted,
                         "start_cost": start_score[0], "end_cost": best[0][0], "lam": lam,
                         "near_mult": near_mult, "cp_fraction": cp_fraction})

    policy.__name__ = name
    return policy
