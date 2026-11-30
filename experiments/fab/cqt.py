"""Critical queue time (CQT) tracking for SMT2020 in PySCFabSim (measurement only).

SMT2020 route columns: a step with STEP_CQT = k and CQT = t means that after the lot
FINISHES processing this step it must START processing step k within t. Upstream
PySCFabSim has this commented out (and would start the clock at dispatch), so we track it in
a plugin without changing dispatching.

Exact clock (from PySCFabSim's timing, instance.dispatch / get_times):
  lot_done = dispatch_time + setup + (processing + load + unload) + transport_to_next_step
  * processing START of a step = dispatch_time + setup
  * processing END of a step   = LotDoneEvent time - transport_to_next_step
The plugin recovers setup and transport per lot from the lot's cumulative
`processing_time` / `transport_time` counters, which get_times increments at dispatch.
A breakdown during processing shifts the LotDoneEvent (instance.handle_breakdown), so the
recovered END includes the repair delay, as it should.

Windows: a lot can hold several open windows (overlapping segments). A window closes at the
first dispatch whose step order >= its target (also covers a skipped sampling step).
A rework that sends the lot back before the target leaves the window open until the target
is reached again (counted once).
"""
from plugins.interface import IPlugin


def _target(step):
    v = getattr(step, "cqt_for_step", None)
    if v in (None, "") or getattr(step, "cqt_time", None) in (None, 0):
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _order(step):
    return int(float(step.order))


class CQTPlugin(IPlugin):
    def __init__(self, measure_from=0):
        self.measure_from = measure_from     # seconds; only windows closing after this count
        self.segments = 0
        self.violations = 0
        self.excess = 0.0                    # total seconds past the deadline
        self.severe = 0                      # violations exceeding the window length itself
        self.by_window = {}                  # (part, from_step, to_step) -> [segments, violations]
        self.violated_lots = set()

    # -- per-lot bookkeeping ---------------------------------------------------------------
    def on_dispatch(self, instance, machine, lots, machine_end_time, lot_end_time):
        now = instance.current_time
        for lot in lots:
            dproc = lot.processing_time - getattr(lot, "_cqt_pt", 0)
            dtt = lot.transport_time - getattr(lot, "_cqt_tt", 0)
            lot._cqt_pt, lot._cqt_tt = lot.processing_time, lot.transport_time
            lot._cqt_last_tt = dtt
            setup = max(0.0, lot_end_time - now - dproc - dtt)
            start = now + setup                       # actual processing start
            if lot.actual_step is None:
                continue
            cur = _order(lot.actual_step)
            keep = []
            for (frm, tgt, deadline, length) in getattr(lot, "_cqt_open", []):
                if cur < tgt:
                    keep.append((frm, tgt, deadline, length))
                    continue
                if start >= self.measure_from:
                    key = (lot.part_name, frm, tgt)
                    rec = self.by_window.setdefault(key, [0, 0])
                    rec[0] += 1
                    self.segments += 1
                    late = start - deadline
                    if late > 0:
                        rec[1] += 1
                        self.violations += 1
                        self.excess += late
                        self.severe += late > length
                        self.violated_lots.add(lot.idx)
            lot._cqt_open = keep

    def on_step_done(self, instance, lot, step):
        if step is None:
            return
        tgt = _target(step)
        if tgt is None:
            return
        end = instance.current_time - getattr(lot, "_cqt_last_tt", 0)   # processing end
        lot._cqt_open = getattr(lot, "_cqt_open", []) + [(_order(step), tgt, end + step.cqt_time, step.cqt_time)]

    def summary(self):
        return {"cqt_segments": self.segments, "cqt_violations": self.violations,
                "cqt_violation_%": round(100 * self.violations / max(1, self.segments), 2),
                "cqt_violated_lots": len(self.violated_lots),
                "cqt_excess_h_per_violation": round(self.excess / 3600 / max(1, self.violations), 2),
                "cqt_severe_%": round(100 * self.severe / max(1, self.violations), 1)}
