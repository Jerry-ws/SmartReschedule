"""CQT-aware dispatching for SMT2020 / PySCFabSim.

  fifo, cr      fab practice (upstream PySCFabSim rules, CQT-blind)
  qt_urgency    'CQT slack first' (simpler than QTCR, which also weighs remaining work): hot lots first, then lots inside an open CQT window by least
                remaining slack, then FIFO (our implementation of the idea in Kopp et al.,
                WSC 2020; not their exact code)
  qt_stop:K     qt_urgency + STATIC entrance stop (the known idea, cf. Kopp et al. WSC 2020;
                simplified): hold a lot about to open a CQT window while the target tool
                family has more than K lots queued per tool-batch, i.e. q / (tools x batch) > K
  qt_gate       qt_urgency + predictive entrance control (this project): a lot about to
                START a step that opens a CQT window is held back if the predicted time to
                reach the window's target step exceeds alpha x window length. Prediction =
                processing of the intermediate steps + queue-based wait at the target tool
                family: (lots queued there) x mean processing / (tools x batch size).
                A lot is never held longer than its own window length (no starvation).

Rules only re-order or hold lots; batching, setups, min-runs, dedications and
breakdowns stay exactly as in the simulator.
"""
from __future__ import annotations

import math

INF = float("inf")


def _open_slack(lot, now):
    w = getattr(lot, "_cqt_open", None)
    if not w:
        return INF
    return min(d for (_, _, d, _) in w) - now


def _setup_part(lot, machine, setups, get_setup):
    return (0 if machine.min_runs_left is None or machine.min_runs_setup == lot.actual_step.setup_needed else 1,
            get_setup(lot.actual_step.setup_needed, machine, lot.actual_step.setup_time, setups))


def make_qt_urgency(get_setup):
    def ptuple(lot, time, machine=None, setups=None):
        s = _open_slack(lot, time)
        q = (0, s) if s < INF else (1, 0.0)
        if machine is not None:
            lot.ptuple = (*_setup_part(lot, machine, setups, get_setup), -lot.priority, *q, lot.free_since)
            return lot.ptuple
        return (-lot.priority, *q, lot.free_since)
    return ptuple


class Gate:
    """Predictive entrance control for CQT windows."""

    def __init__(self, instance, alpha=1.0, static_k=None):
        self.inst = instance
        self.alpha = alpha
        self.static_k = static_k                     # set -> static queue-length entrance stop
        self.held = 0
        self.decisions = 0

    def _target_info(self, lot):
        st = lot.actual_step
        v = getattr(st, "cqt_for_step", None)
        if v in (None, "") or not getattr(st, "cqt_time", None):
            return None
        tgt = int(float(v))
        inter, target = 0.0, None
        for s in lot.remaining_steps:
            o = int(float(s.order))
            if o == tgt:
                target = s
                break
            if o > tgt:
                break
            inter += s.processing_time.avg()
        if target is None:
            return None
        return st.cqt_time, inter + st.processing_time.avg(), target

    def predicted_wait(self, target):
        ms = self.inst.family_machines[target.family]
        if not ms:
            return 0.0
        q = len(ms[0].waiting_lots)                 # every tool of a family sees the same queue
        busy_free = sum(1 for m in ms if m in self.inst.usable_machines)
        b = max(1, target.batch_max)
        return math.ceil((q + 1) / b) * target.processing_time.avg() / max(1, len(ms)) * (1 if busy_free else 1.5)

    def hold(self, lot, now):
        info = self._target_info(lot)
        if info is None:
            return False
        window, inter, target = info
        if lot.priority > 10:                        # hot lots are never held
            return False
        since = getattr(lot, "_gate_since", None)
        if since is not None and now - since > window:
            return False                             # starvation guard
        if self.static_k is not None:
            ms = self.inst.family_machines[target.family]
            risky = len(ms[0].waiting_lots) / max(1, len(ms) * max(1, target.batch_max)) > self.static_k if ms else False
        else:
            risky = inter + self.predicted_wait(target) > self.alpha * window
        if risky:
            if since is None:
                lot._gate_since = now
            return True
        lot._gate_since = None
        return False


def select_with_gate(G, instance, dispatcher, gate):
    """Wrap PySCFabSim's machine-centric selection, hiding lots the gate holds back."""
    for machine in instance.usable_machines:
        break
    now = instance.current_time
    orig = machine.waiting_lots
    keep = [l for l in orig if not gate.hold(l, now)]
    gate.decisions += 1
    if len(keep) < len(orig):
        gate.held += 1
    if not keep:
        return machine, None
    machine.waiting_lots = keep
    try:
        m2, lots = G.get_lots_to_dispatch_by_machine(instance, dispatcher, machine)
    finally:
        machine.waiting_lots = orig
    return m2, lots
