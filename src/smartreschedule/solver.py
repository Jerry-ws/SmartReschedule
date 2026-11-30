"""CP-SAT model for (re)scheduling the not-yet-started operations of a flexible job shop.

Supports: machine eligibility, job precedence + transport lag, release dates, machines
blocked by in-progress work and by (estimated) downtime windows, sequence-dependent setups
(AddCircuit), and a *repair scope*: operations outside the scope keep their machine and
their relative order on that machine (they may only be re-timed).

Objectives
----------
  mode="tard"  : min  sum_j w_j T_j  +  lam * Stab
  mode="stab"  : min  Stab   s.t.  sum_j w_j T_j <= tard_cap       (lexicographic 2nd stage)
  Stab = sum_o phi_o * (pbar * reassigned_o + dev_coef * |S_o - S_o^base|)
  phi_o = exp(-(S_o^base - now)^+ / tau)     (changes close to "now" cost more)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from .instance import Instance, OpKey

Plan = dict[OpKey, tuple[int, int, int]]          # op -> (machine, start, end)


@dataclass
class State:
    now: int
    remaining: list[OpKey]                       # ops to schedule (not started)
    fixed: dict[OpKey, tuple[int, int, int]]     # started ops: (machine, start, expected end)
    down: list[tuple[int, int, int]] = field(default_factory=list)   # (machine, start, end) estimated
    base: Plan = field(default_factory=dict)     # last published plan (for stability)


@dataclass
class SolveResult:
    plan: Plan
    status: str
    tard: int
    stab: float
    wall: float
    n_free: int


def phi(base_start: int, now: int, tau: float) -> float:
    return math.exp(-max(0, base_start - now) / tau)


def solve(inst: Instance, st: State, scope: set[OpKey] | None = None, mode: str = "tard",
          lam: float = 0.0, dev_coef: float = 0.0, seq_coef: float = 1.0, tau: float | None = None,
          tard_cap: int | None = None, time_limit: float = 10.0, workers: int = 8,
          seed: int = 0, hint: Plan | None = None, deterministic: float | None = None,
          debug_fix_hint: bool = False, soft_scope: set | None = None,
          soft_mult: float = 10.0, anchor: Plan | None = None,
          tails: dict | None = None, pinned: set | None = None) -> SolveResult:
    """``anchor``: plan whose machines/orders frozen ops keep (default: the published
    plan). Stability is always measured against the published plan ``st.base``.
    ``pinned``: ops locked by the planner (hard): each keeps its published machine AND its
    published machine predecessor; no other op may be placed between the two."""
    t0 = time.perf_counter()
    jobs = inst.job
    rem = list(st.remaining)
    remset = set(rem)
    tau = tau or 2.0 * inst.shift_len
    pbar = inst.mean_p()
    m = cp_model.CpModel()

    # ---------------- horizon
    longest = sum(max(inst.options(o).values()) for o in rem)
    setup_ub = sum(inst.setup_time(mm, None, o) for o in rem for mm in [next(iter(inst.options(o)))]) if inst.has_setup() else 0
    last_down = max([e for _, _, e in st.down] + [st.now])
    fixed_end = max([e for _, _, e in st.fixed.values()] + [st.now])
    H = int(max(last_down, fixed_end, max(j.release for j in inst.jobs)) + longest + setup_ub + inst.lag * len(rem) + 1)

    S, E, X, I, XB, LB = {}, {}, {}, {}, {}, {}
    by_m: dict[int, list[OpKey]] = {}
    # pinned ops and their published predecessors are held on their published machine
    pin_pred: dict = {}
    if pinned:
        seqs: dict = {}
        for o in sorted((o for o in rem if o in st.base), key=lambda o: (st.base[o][1], o)):
            seqs.setdefault(st.base[o][0], []).append(o)
        for ops_ in seqs.values():
            for a_, b_ in zip([None] + ops_, ops_):
                if b_ in pinned:
                    pin_pred[b_] = a_
    hard = set(pin_pred) | {a_ for a_ in pin_pred.values() if a_ is not None}
    for o in rem:
        j = jobs[o[0]]
        lb = max(st.now, j.release)
        S[o] = m.NewIntVar(lb, H, f"s{o}")
        LB[o] = lb
        E[o] = m.NewIntVar(lb, H, f"e{o}")
        opts = inst.options(o)
        anc = anchor if anchor is not None else st.base
        free = scope is None or o in scope or o not in anc or anc[o][0] not in opts
        if o in hard and st.base[o][0] in opts:
            allowed = {st.base[o][0]: opts[st.base[o][0]]}
        else:
            allowed = opts if free else {anc[o][0]: opts[anc[o][0]]}
        lits = []
        for mm, d in allowed.items():
            x = m.NewBoolVar(f"x{o}_{mm}") if len(allowed) > 1 else m.NewConstant(1)
            iv = m.NewOptionalIntervalVar(S[o], d, E[o], x, f"i{o}_{mm}")
            X[o, mm], I[o, mm] = x, iv
            if len(allowed) > 1:
                XB[o, mm] = x
            by_m.setdefault(mm, []).append(o)
            lits.append(x)
        m.AddExactlyOne(lits)

    # ---------------- precedence inside jobs
    for o in rem:
        jid, k = o
        if k == 0:
            continue
        p = (jid, k - 1)
        if p in remset:
            m.Add(S[o] >= E[p] + inst.lag)
        elif p in st.fixed:
            m.Add(S[o] >= st.fixed[p][2] + inst.lag)

    # ---------------- machines: fixed in-progress work, downtime, no overlap, setups
    segs: dict[int, list[tuple[int, int]]] = {}
    last_on_m: dict[int, tuple[OpKey, int]] = {}
    for o, (mm, s, e) in st.fixed.items():
        if e > st.now:
            segs.setdefault(mm, []).append((max(s, st.now), e))
        if mm not in last_on_m or e > last_on_m[mm][1]:
            last_on_m[mm] = (o, e)
    for mm, s, e in st.down:
        if e > st.now:
            segs.setdefault(mm, []).append((max(s, st.now), e))
    blocked: dict[int, list] = {}
    for mm, lst in segs.items():                 # merge overlapping blocked time
        lst.sort()
        merged = [list(lst[0])]
        for a, b in lst[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        blocked[mm] = [m.NewIntervalVar(a, b - a, b, f"blk{mm}_{a}") for a, b in merged if b > a]
    for mm in set(by_m) | set(blocked):
        ivs = [I[o, mm] for o in by_m.get(mm, [])] + blocked.get(mm, [])
        if len(ivs) > 1:
            m.AddNoOverlap(ivs)
    ARC: dict = {}                               # (machine, from, to) -> literal, "D" = depot
    PAIR: list = []                              # (y, a, b, machine) order-keeping literals
    if inst.has_setup():
        for mm, ops in by_m.items():
            # setup may be done while the machine idles (same rule as the execution model);
            # S >= now is already in the variable's lower bound
            ready = last_on_m[mm][1] if mm in last_on_m else 0
            prev = last_on_m[mm][0] if mm in last_on_m else None
            arcs = [(0, 0, m.NewBoolVar(""))]   # depot self-loop: machine left empty
            ARC[mm, "D", "D"] = arcs[0][2]
            idx = {o: i + 1 for i, o in enumerate(ops)}
            for o in ops:
                i = idx[o]
                arcs.append((i, i, X[o, mm].Not()))
                a0 = m.NewBoolVar("")
                arcs.append((0, i, a0))
                ARC[mm, "D", o] = a0
                m.Add(S[o] >= ready + inst.setup_time(mm, prev, o)).OnlyEnforceIf(a0)
                ae = m.NewBoolVar("")
                arcs.append((i, 0, ae))
                ARC[mm, o, "D"] = ae
                for q in ops:
                    if q == o or q[0] == o[0] and q[1] < o[1]:
                        continue          # same job, q earlier -> q cannot follow o
                    a = m.NewBoolVar("")
                    arcs.append((i, idx[q], a))
                    ARC[mm, o, q] = a
                    m.Add(S[q] >= E[o] + inst.setup_time(mm, o, q)).OnlyEnforceIf(a)
            if len(ops) == 1:
                o = ops[0]
                m.Add(S[o] >= ready + inst.setup_time(mm, prev, o)).OnlyEnforceIf(X[o, mm])
                continue
            m.AddCircuit(arcs)

    # ---------------- repair scope: frozen ops keep machine and relative order
    if scope is not None:
        keep: dict[int, list[OpKey]] = {}
        anc = anchor if anchor is not None else st.base
        for o in rem:
            if o in scope or o not in anc:
                continue
            keep.setdefault(anc[o][0], []).append(o)
        for mm, ops in keep.items():
            ops.sort(key=lambda o: anc[o][1])
            for a, b in zip(ops, ops[1:]):
                if (a, mm) in X and (b, mm) in X:
                    m.Add(S[b] >= E[a])

    # ---------------- pinned (locked) ops: keep the published predecessor
    for b_, a_ in pin_pred.items():
        mm = st.base[b_][0]
        if (b_, mm) not in X:
            continue
        if a_ is not None:
            m.Add(S[b_] >= E[a_])
        for q in by_m.get(mm, []):
            if q in (a_, b_):
                continue
            on = [XB[q, mm]] if (q, mm) in XB else []   # only binds if q runs on mm
            if a_ is None:                       # b_ is the first op on mm: nothing before it
                c = m.Add(S[q] >= E[b_])
                if on:
                    c.OnlyEnforceIf(on)
                continue
            v = m.NewBoolVar("")
            m.Add(E[q] <= S[a_]).OnlyEnforceIf([v] + on)
            m.Add(S[q] >= E[b_]).OnlyEnforceIf([v.Not()] + on)

    # ---------------- tardiness
    tard_terms = []
    for jid in {o[0] for o in rem}:
        j = jobs[jid]
        last = max(o for o in rem if o[0] == jid)        # last op of this job in the model
        tail = (tails or {}).get(jid, 0)                  # remaining work beyond the window
        T = m.NewIntVar(0, H + tail, f"T{jid}")
        m.Add(T >= E[last] + tail - j.due)
        tard_terms.append(j.weight * T)
    tard = sum(tard_terms) if tard_terms else 0

    # ---------------- stability
    SC = 100
    stab_terms = []

    def mult(o):
        """Soft repair scope (Predict-and-Search style): ops predicted to stay may still
        change, but each such change costs soft_mult times more."""
        return soft_mult if soft_scope is not None and o not in soft_scope else 1.0
    for o in rem:
        if o not in st.base:
            continue
        bm, bs, _ = st.base[o]
        w = phi(bs, st.now, tau)
        if (o, bm) in X:
            stab_terms.append(int(round(SC * w * pbar * mult(o))) * (1 - X[o, bm]))
        else:
            stab_terms.append(int(round(SC * w * pbar * mult(o))))
        if dev_coef > 0:
            dv = m.NewIntVar(0, H, f"dv{o}")
            m.AddAbsEquality(dv, S[o] - bs)
            stab_terms.append(int(round(SC * w * dev_coef)) * dv)
    if seq_coef > 0:
        # order breaks: consecutive pairs (a, b) of the published plan on the same machine
        # should stay consecutive-in-order on that machine
        on_m: dict[int, list[OpKey]] = {}
        for o in rem:
            if o in st.base:
                on_m.setdefault(st.base[o][0], []).append(o)
        for mm, ops in on_m.items():
            ops.sort(key=lambda o: st.base[o][1])
            for a, b in zip(ops, ops[1:]):
                if (a, mm) not in X or (b, mm) not in X:
                    continue
                y = m.NewBoolVar("")
                m.AddImplication(y, X[a, mm]) if (a, mm) in XB else None
                m.AddImplication(y, X[b, mm]) if (b, mm) in XB else None
                m.Add(S[b] >= E[a]).OnlyEnforceIf(y)
                PAIR.append((y, a, b, mm))
                w = phi(st.base[b][1], st.now, tau)
                stab_terms.append(int(round(SC * w * pbar * seq_coef * mult(b))) * (1 - y))
    stab = sum(stab_terms) if stab_terms else 0

    if mode == "tard":
        if lam > 0:
            m.Minimize(1000 * SC * tard + int(round(lam * 1000)) * stab)
        else:
            m.Minimize(tard)
    elif mode == "stab":
        m.Add(tard <= int(tard_cap))
        m.Minimize(stab)
    else:
        raise ValueError(mode)

    _hints = []
    _add_hint = m.AddHint
    def _hint(v, val):
        _hints.append((v, val))
        _add_hint(v, val)
    m.AddHint = _hint
    # ---------------- hints: a complete, feasible hint (e.g. the right-shift plan) makes
    # the solver's first solution at least as good as keeping the published structure
    H_ = {}
    for o in rem:
        h = (hint or {}).get(o) or (None if hint else st.base.get(o))
        if h is not None and (o, h[0]) in X:
            H_[o] = h
    for o, (hm, hs, he) in H_.items():
        m.AddHint(S[o], min(max(hs, LB[o]), H))
        m.AddHint(E[o], min(max(hs, LB[o]), H) + inst.options(o)[hm])
        for mm in inst.options(o):
            if (o, mm) in XB:
                m.AddHint(XB[o, mm], 1 if mm == hm else 0)
    if ARC and len(H_) == len(rem):
        seqh: dict[int, list] = {}
        for o, (hm, hs, _) in sorted(H_.items(), key=lambda kv: kv[1][1]):
            seqh.setdefault(hm, []).append(o)
        on = {(k[0], k[1], k[2]): 0 for k in ARC}
        for mm in by_m:
            ops = seqh.get(mm, [])
            if not ops:
                on[mm, "D", "D"] = 1
                continue
            on[mm, "D", ops[0]] = 1
            on[mm, ops[-1], "D"] = 1
            for a, b in zip(ops, ops[1:]):
                on[mm, a, b] = 1
        for k, lit in ARC.items():
            if k in on:
                m.AddHint(lit, on[k])
    for y, a, b, mm in PAIR:
        if a in H_ and b in H_:
            m.AddHint(y, int(H_[a][0] == mm and H_[b][0] == mm and H_[b][1] >= H_[a][2]))

    if debug_fix_hint:
        for v, val in _hints:
            nm = v.Name() if hasattr(v, "Name") else ""
            if debug_fix_hint is True or any(nm.startswith(pfx) for pfx in debug_fix_hint):
                m.Add(v == val)
    sv = cp_model.CpSolver()
    p = sv.parameters
    p.num_workers = workers
    p.random_seed = seed
    if deterministic:
        p.max_deterministic_time = deterministic
        p.max_time_in_seconds = max(60.0, 6 * time_limit)
        if workers > 1:
            p.interleave_search = True
    else:
        p.max_time_in_seconds = time_limit
    status = sv.Solve(m)
    name = sv.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SolveResult({}, name, -1, -1, time.perf_counter() - t0, len(rem) if scope is None else len(scope & remset))
    plan = {}
    for o in rem:
        for mm in inst.options(o):
            if (o, mm) in X and sv.Value(X[o, mm]):
                plan[o] = (mm, sv.Value(S[o]), sv.Value(E[o]))
    tv = int(sum(sv.Value(t) for t in tard_terms)) if tard_terms else 0
    sb = float(sv.Value(stab)) / SC if stab_terms else 0.0
    return SolveResult(plan, name, tv, sb, time.perf_counter() - t0,
                       len(rem) if scope is None else len(scope & remset))


def solve_windowed(inst: Instance, st: State, window_end: int, scope: set[OpKey] | None = None,
                   anchor: Plan | None = None, **kw) -> SolveResult:
    """Rolling-window repair: only ops that start before ``window_end`` in the anchor plan
    (plus the scope and their job predecessors) enter the CP model. Later ops keep their
    machine and order and are appended by the execution model; their remaining work enters
    the objective as a tail on their job's last in-window operation. Model size then
    depends on the disruption, not on the size of the plant."""
    from .sim import execute, run_with_windows   # local import: sim imports this module
    t0 = time.perf_counter()
    anc = dict(anchor if anchor is not None else st.base)
    rem = list(st.remaining)
    inc = {o for o in rem if o not in anc or anc[o][1] < window_end or (scope is not None and o in scope)}
    for o in list(inc):                                    # close under job predecessors
        for k in range(o[1]):
            if (o[0], k) in st.fixed:
                continue
            inc.add((o[0], k))
    inc &= set(rem)
    exc = [o for o in rem if o not in inc]
    tails: dict[int, int] = {}
    for o in exc:
        tails[o[0]] = tails.get(o[0], 0) + min(inst.options(o).values()) + inst.lag
    sub = State(now=st.now, remaining=[o for o in rem if o in inc], fixed=st.fixed, down=st.down,
                base={o: v for o, v in st.base.items() if o in inc})
    hint = kw.pop("hint", None)
    r = solve(inst, sub, scope=(scope & inc) if scope is not None else None, anchor=anc, tails=tails,
              hint={o: v for o, v in (hint or {}).items() if o in inc} or None, **kw)
    if not r.plan:
        return r
    # complete: in-window ops by their new start, then out-of-window ops in anchor order
    full = {**st.fixed, **r.plan}
    for o in exc:
        full[o] = anc[o]
    seq: dict[int, list[OpKey]] = {}
    key = lambda o: (0 if o in st.fixed else 1 if o in r.plan else 2, full[o][1], o)
    for o in sorted(full, key=key):
        seq.setdefault(full[o][0], []).append(o)
    assign = {o: v[0] for o, v in full.items()}
    dur = {o: inst.options(o)[assign[o]] for o in rem}
    for o, (mm, s_, e_) in st.fixed.items():
        dur[o] = max(1, e_ - s_)
    win: dict[int, list] = {}
    for mm, s_, e_ in st.down:
        win.setdefault(mm, []).append((s_, e_))
    real, _ = execute(inst, assign, seq, dur, {mm: sorted(v) for mm, v in win.items()},
                      fixed_start={o: v[1] for o, v in st.fixed.items()}, now=st.now,
                      fixed_end={o: v[2] for o, v in st.fixed.items()})
    plan = {o: real[o] for o in rem}
    return SolveResult(plan, r.status, r.tard, r.stab, time.perf_counter() - t0, r.n_free)
