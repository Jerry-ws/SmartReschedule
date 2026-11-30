"""Shop-floor execution model (the "factory"), separate from the planning model.

* A plan fixes, for every operation, a machine and the order on that machine.
* Execution starts each operation as early as the floor allows: machine free (+ setup),
  job predecessor finished (+ transport lag), release date, machine up.
* Reality differs from the plan: true durations are noisy, failures interrupt running
  work (the remaining work resumes after repair, with a re-setup), repairs take their
  TRUE time while the planner only knows an ESTIMATE.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .instance import Instance, OpKey
from .solver import Plan


@dataclass
class Breakdown:
    machine: int
    start: int
    true_repair: int
    est_repair: int


def run_with_windows(s: int, d: int, windows: list[tuple[int, int]], resetup: int) -> tuple[int, int, int]:
    """Process d units from s on a machine with sorted down windows.
    Returns (actual start, end, number of interruptions)."""
    t, rem, started, n_int = s, d, None, 0
    for b, e in windows:
        if e <= t:
            continue
        if b <= t:                      # machine down when we want to (re)start
            t = e + (resetup if started is not None else 0)
            continue
        if b >= t + rem:
            break
        if started is None:
            started = t
        rem -= b - t                    # interrupted at b
        t = e + resetup
        n_int += 1
    if started is None:
        started = t
    return started, t + rem, n_int


def sequences_from(plan: Plan, first=frozenset()) -> dict[int, list[OpKey]]:
    """Machine sequences ordered by start time; ops in ``first`` (already started in
    reality) always precede ops that have not started."""
    seq: dict[int, list[OpKey]] = {}
    for o, (m, s, _) in sorted(plan.items(), key=lambda kv: (kv[0] not in first, kv[1][1], kv[0])):
        seq.setdefault(m, []).append(o)
    return seq


def execute(inst: Instance, assign: dict[OpKey, int], seq: dict[int, list[OpKey]],
            dur: dict[OpKey, int], windows: dict[int, list[tuple[int, int]]],
            fixed_start: dict[OpKey, int] | None = None, now: int = 0,
            fixed_end: dict[OpKey, int] | None = None) -> tuple[Plan, dict]:
    """Earliest-start execution of a fixed assignment + machine sequence.

    ``dur`` gives the processing time on the assigned machine; ``windows`` the down windows
    per machine; ``fixed_start`` actual start times already observed (history)."""
    fixed_start = fixed_start or {}
    jobs = inst.job
    pos = {m: 0 for m in seq}
    mfree = {m: 0 for m in seq}
    mlast: dict[int, OpKey | None] = {m: None for m in seq}
    done: dict[OpKey, int] = {}
    out: Plan = {}
    setup_total, n_int = 0, 0
    pending = sum(len(v) for v in seq.values())
    progress = True
    while pending and progress:
        progress = False
        for m, ops in seq.items():
            while pos[m] < len(ops):
                o = ops[pos[m]]
                jid, k = o
                if k > 0 and (jid, k - 1) not in done:
                    break
                su = inst.setup_time(m, mlast[m], o)
                if o in fixed_start:
                    s0 = fixed_start[o]
                else:
                    s0 = max(mfree[m] + su, jobs[jid].release, now)
                    if k > 0:
                        s0 = max(s0, done[(jid, k - 1)] + inst.lag)
                if mlast[m] is not None or o not in fixed_start:
                    setup_total += su
                rs = inst.setup_time(m, o, o)
                if fixed_end and o in fixed_end:
                    s, e, ni = s0, fixed_end[o], 0      # expected end already known
                else:
                    s, e, ni = run_with_windows(s0, dur[o], windows.get(m, []), rs)
                if o in fixed_start:
                    s = fixed_start[o]
                n_int += ni
                setup_total += ni * rs
                out[o] = (m, s, e)
                done[o] = e
                mfree[m], mlast[m] = e, o
                pos[m] += 1
                pending -= 1
                progress = True
    if pending:
        raise RuntimeError("plan is not executable (cyclic machine/job order)")
    return out, {"setup_total": setup_total, "interruptions": n_int}


def dispatch(inst: Instance, remaining: list[OpKey], fixed: dict[OpKey, tuple[int, int, int]],
             now: int, down: list[tuple[int, int, int]], rule: str = "edd",
             assign: dict[OpKey, int] | None = None) -> Plan:
    """Serial list scheduling (no solver). rule='edd': least slack per weight first; each op
    goes to the eligible machine that finishes it earliest including setup and downtime.
    If ``assign`` is given the machine is forced (used to append rush orders)."""
    jobs = inst.job
    remset = set(remaining)
    mfree = {m: now for m in range(inst.n_machines)}
    mlast: dict[int, OpKey | None] = {m: None for m in range(inst.n_machines)}
    jdone: dict[int, int] = {}
    for o, (m, s, e) in fixed.items():
        if e > mfree[m] or mlast[m] is None:
            mfree[m] = max(mfree[m], e)
            mlast[m] = o
        jdone[o[0]] = max(jdone.get(o[0], 0), e)
    win: dict[int, list[tuple[int, int]]] = {}
    for m, s, e in down:
        win.setdefault(m, []).append((s, e))
    for v in win.values():
        v.sort()
    nxt = {}
    for o in remaining:
        if o[0] not in nxt or o[1] < nxt[o[0]]:
            nxt[o[0]] = o[1]
    plan: Plan = {}
    rem_work = {jid: sum(min(inst.options((jid, k)).values()) for k in range(len(jobs[jid].ops))
                         if (jid, k) in remset) for jid in nxt}
    def best_option(o):
        jid = o[0]
        j = jobs[jid]
        ready = max(j.release, now, jdone[jid] + inst.lag if jid in jdone else 0)
        opts = inst.options(o) if assign is None or o not in assign else {assign[o]: inst.options(o)[assign[o]]}
        best = None
        for m, d in opts.items():
            su = inst.setup_time(m, mlast[m], o)
            s, e, _ = run_with_windows(max(ready, mfree[m] + su), d, win.get(m, []), 0)
            if best is None or e < best[2]:
                best = (m, s, e)
        return best

    while nxt:
        # active schedule generation: the op that can finish first defines a conflict
        # window; inside it the most urgent op (least slack per unit weight) is chosen.
        cand = {jid: best_option((jid, k)) for jid, k in nxt.items()}
        c_min = min(c[2] for c in cand.values())
        conflict = [jid for jid, c in cand.items() if c[1] < c_min]
        def urgency(jid):
            j = jobs[jid]
            slack = j.due - cand[jid][1] - rem_work[jid]
            return (slack / j.weight if rule == "edd" else cand[jid][1], cand[jid][1])
        jid = min(conflict, key=urgency)
        o = (jid, nxt[jid])
        m, s, e = cand[jid]
        plan[o] = (m, s, e)
        mfree[m], mlast[m] = e, o
        jdone[jid] = e
        rem_work[jid] -= min(inst.options(o).values())
        k = o[1] + 1
        if (jid, k) in remset:
            nxt[jid] = k
        else:
            del nxt[jid]
    return plan


def weighted_tardiness(inst: Instance, plan: Plan) -> tuple[int, int, int]:
    """(sum w_j T_j, sum T_j, tardy jobs) for jobs whose last op is in the plan."""
    wt = tt = n = 0
    for j in inst.jobs:
        last = (j.id, len(j.ops) - 1)
        if last in plan:
            T = max(0, plan[last][2] - j.due)
            wt += j.weight * T
            tt += T
            n += T > 0
    return wt, tt, n
