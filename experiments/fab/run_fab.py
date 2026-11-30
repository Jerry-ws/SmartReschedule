"""Run the revised PySCFabSim (SMT2020) with a dispatching rule for a given number of days.

Our own runner: the upstream greedy.run_greedy hard-codes dataset/days/seed and needs wandb.
  python experiments/fab/run_fab.py --dataset SMT2020_HVLM --days 30 --dispatcher fifo --seed 0
"""
import argparse
import os
import sys
import time
from pathlib import Path

SIM = Path(__file__).resolve().parents[2] / "external" / "pyscfabsim"
sys.path.insert(0, str(SIM / "simulation"))

from dispatching.dispatcher import dispatcher_map  # noqa: E402
from file_instance import FileInstance  # noqa: E402
from randomizer import Randomizer  # noqa: E402
from read import read_all  # noqa: E402
import greedy as G  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cqt import CQTPlugin  # noqa: E402
import rules as R  # noqa: E402
from dispatching.dispatcher import Dispatchers  # noqa: E402


def run(dataset="SMT2020_HVLM", days=30, dispatcher="fifo", seed=0, wip=True, batch_strat="Demand", warmup_days=0,
        alpha=1.0):
    cwd = os.getcwd()
    os.chdir(SIM)
    try:
        files = read_all("datasets/" + dataset)
        if not wip:
            files["WIP.txt"] = files.get("WIPempty.txt") or files.get("WIPemty.txt")
        run_to = 3600 * 24 * days
        Randomizer().random.seed(seed)
        cqt = CQTPlugin(measure_from=warmup_days * 86400)
        inst = FileInstance(files, run_to, True, [cqt], None, batch_strat)
        inst.cqt_plugin = cqt
        gate = None
        if dispatcher in ("qt_urgency", "qt_gate", "qt_stop"):
            disp = R.make_qt_urgency(Dispatchers.get_setup)
            if dispatcher == "qt_gate":
                gate = R.Gate(inst, alpha)
            elif dispatcher == "qt_stop":
                gate = R.Gate(inst, static_k=alpha)      # for qt_stop the number is K
        else:
            disp = dispatcher_map[dispatcher]
        inst.gate = gate
        t0 = time.perf_counter()
        while not inst.done:
            done = inst.next_decision_point()
            if done or inst.current_time > run_to:
                break
            if gate is None:
                machine, lots = G.get_lots_to_dispatch_by_machine(inst, disp)
            else:
                machine, lots = R.select_with_gate(G, inst, disp, gate)
            if lots is None:
                inst.usable_machines.remove(machine)
            else:
                inst.dispatch(machine, lots)
        inst.finalize()
        return inst, time.perf_counter() - t0
    finally:
        os.chdir(cwd)


def kpis(inst, days, warmup_days=0):
    """Lot KPIs over the measurement window only (lots finished after the warm-up)."""
    t0 = warmup_days * 86400
    done = [l for l in inst.done_lots if l.done_at is not None and l.done_at >= t0]
    late = [l for l in done if l.done_at > l.deadline_at]
    ct = [(l.done_at - l.release_at) / 86400 for l in done]
    hot = [l for l in done if getattr(l, "priority", 0) and l.priority > 10]
    return {"done_lots": len(done), "wafers_out": sum(getattr(l, "pieces", 25) for l in done),
            "on_time_%": round(100 * (1 - len(late) / max(1, len(done))), 2),
            "mean_CT_days": round(sum(ct) / max(1, len(ct)), 2),
            "mean_tardiness_h": round(sum(l.done_at - l.deadline_at for l in late) / 3600 / max(1, len(done)), 2),
            "wip_end": len(inst.active_lots), "hot_done": len(hot),
            **inst.cqt_plugin.summary(), "days": days, "warmup_days": warmup_days,
            "gate_held_%": round(100 * inst.gate.held / max(1, inst.gate.decisions), 2) if inst.gate else 0.0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="SMT2020_HVLM")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--dispatcher", default="fifo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.0)
    a = ap.parse_args()
    inst, wall = run(a.dataset, a.days, a.dispatcher, a.seed, warmup_days=a.warmup, alpha=a.alpha)
    print(kpis(inst, a.days, a.warmup), f"wall {wall:.0f}s")
