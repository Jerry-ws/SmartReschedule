"""Per-operation features available at the moment a disruption is observed.

Only planner-side information is used: the published plan, the observed state, the
ESTIMATED repair time. Nothing here reads true repair times or future events.
"""
from __future__ import annotations

import numpy as np

from .instance import Instance, OpKey
from .sim import execute, sequences_from
from .solver import Plan, State

FEATURES = [
    "on_down_machine", "overlaps_down", "dt_start", "dt_start_rel_down", "rs_delay",
    "job_rs_tard_w", "job_rs_late", "job_slack_base", "weight", "ops_left", "n_eligible",
    "alt_ratio", "eligible_on_down", "on_alt_of_down_ops", "job_touches_down",
    "downstream_of_down", "mach_busy_near", "rush_event", "shares_rush_machine",
    "down_len", "job_rs_delay_end", "frac_jobs_late_rs", "is_first_remaining",
]


def projection(inst: Instance, st: State) -> Plan:
    """Right-shift projection: keep the published machine + order, re-time with the
    planner's knowledge (nominal durations, estimated downtime)."""
    plan = {o: st.fixed[o] for o in st.fixed}
    plan.update({o: st.base[o] for o in st.remaining if o in st.base})
    seq = sequences_from(plan, set(st.fixed))
    assign = {o: v[0] for o, v in plan.items()}
    dur = {o: inst.options(o)[assign[o]] for o in plan}
    fixed_start = {o: v[1] for o, v in st.fixed.items()}
    win: dict[int, list[tuple[int, int]]] = {}
    for m, s, e in st.down:
        win.setdefault(m, []).append((s, e))
    for v in win.values():
        v.sort()
    # fixed ops keep their expected end: emulate by duration = expected end - start
    for o, (m, s, e) in st.fixed.items():
        dur[o] = max(1, e - s)
    proj, _ = execute(inst, assign, seq, dur, {m: [w for w in v] for m, v in win.items()},
                      fixed_start=fixed_start, now=st.now,
                      fixed_end={o: v[2] for o, v in st.fixed.items()})
    return proj


def op_features(inst: Instance, st: State, rush_ops: set[OpKey]) -> tuple[list[OpKey], np.ndarray, Plan]:
    t = st.now
    pbar = inst.mean_p()
    jobs = inst.job
    proj = projection(inst, st)
    down_m = {m for m, s, e in st.down if s <= t < e}
    down_end = {m: max(e for mm, s, e in st.down if mm == m) for m in down_m}
    dlen = max([down_end[m] - t for m in down_m] + [0])
    rem = [o for o in st.remaining if o in st.base]
    remset = set(st.remaining)
    # jobs' projected completion under right shift
    late = {}
    for j in inst.jobs:
        last = (j.id, len(j.ops) - 1)
        if last in proj:
            late[j.id] = proj[last][2] - j.due
    frac_late = np.mean([v > 0 for v in late.values()]) if late else 0.0
    # ops currently planned on a down machine within its downtime
    down_ops = [o for o in rem if st.base[o][0] in down_m and st.base[o][1] < down_end[st.base[o][0]] + pbar]
    alt_machines = set()
    for o in down_ops:
        alt_machines |= set(inst.options(o)) - {st.base[o][0]}
    jobs_down = {o[0] for o in rem if st.base[o][0] in down_m} | {o[0] for o, v in st.fixed.items() if v[0] in down_m and v[2] > t}
    rush_m = set()
    for o in rush_ops:
        rush_m |= set(inst.options(o))
    first_rem = {}
    for o in st.remaining:
        first_rem[o[0]] = min(first_rem.get(o[0], 10**9), o[1])
    busy: dict[int, int] = {}
    hz = t + max(dlen, inst.shift_len)
    for o in rem:
        m, s, e = st.base[o]
        busy[m] = busy.get(m, 0) + max(0, min(e, hz) - max(s, t))
    X = []
    for o in rem:
        m, s, e = st.base[o]
        j = jobs[o[0]]
        opts = inst.options(o)
        d0 = opts[m] if m in opts else min(opts.values())
        others = [d for mm, d in opts.items() if mm != m]
        overl = any(mm == m and s < de and e > ds for mm, ds, de in st.down)
        ps = proj[o][1] if o in proj else s
        last = (o[0], len(j.ops) - 1)
        lt = late.get(o[0], 0)
        downstream = any((o[0], k) in st.base and st.base[(o[0], k)][0] in down_m for k in range(o[1])) or \
            any(k < o[1] and (o[0], k) in st.fixed and st.fixed[(o[0], k)][0] in down_m and st.fixed[(o[0], k)][2] > t
                for k in range(o[1]))
        base_C = st.base[last][2] if last in st.base else e
        X.append([
            float(m in down_m), float(overl), (s - t) / pbar,
            (s - t) / max(1.0, dlen), (ps - s) / pbar,
            j.weight * max(0, lt) / pbar, float(lt > 0), (j.due - base_C) / pbar, j.weight,
            len(j.ops) - 1 - o[1], len(opts),
            (min(others) / d0) if others else 0.0, float(bool(set(opts) & down_m - {m})),
            float(m in alt_machines), float(o[0] in jobs_down), float(downstream),
            busy.get(m, 0) / max(1, hz - t), float(bool(rush_ops)), float(m in rush_m),
            dlen / pbar, (proj[last][2] - base_C) / pbar if last in proj else 0.0, frac_late,
            float(first_rem.get(o[0]) == o[1]),
        ])
    return rem, np.asarray(X, dtype=float), proj


def rule_scores(rem: list[OpKey], X: np.ndarray) -> np.ndarray:
    """Transparent heuristic scope (the baseline the learned model must beat):
    ops on/at a down machine, ops of jobs that become late under right shift that start
    within the disruption horizon, and ops sitting on alternative machines of displaced
    work within that horizon."""
    f = {n: X[:, i] for i, n in enumerate(FEATURES)}
    near = (f["dt_start_rel_down"] <= 2.0) | (f["dt_start"] <= 1.5)
    s = np.maximum.reduce([
        f["overlaps_down"],
        (f["on_down_machine"] > 0) & near,
        (f["job_rs_late"] > 0) & near,
        (f["job_rs_late"] > 0) & (f["rs_delay"] > 0.05) & (f["dt_start"] <= 4.0),
        (f["on_alt_of_down_ops"] > 0) & near,
        (f["shares_rush_machine"] > 0) & (f["dt_start"] <= 3.0),
    ]).astype(float)
    return s
