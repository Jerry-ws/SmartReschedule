"""Hand-checkable timing of the CQT plugin (fake lot/step objects, numbers in seconds)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "pyscfabsim" / "simulation"))
sys.path.insert(0, str(ROOT / "experiments" / "fab"))

import pytest  # noqa: E402

pytest.importorskip("plugins.interface")
from cqt import CQTPlugin  # noqa: E402


def step(order, cqt_to=None, cqt=None):
    return NS(order=order, cqt_for_step=cqt_to if cqt_to else "", cqt_time=cqt)


def dispatch(p, lot, now, setup, proc, tt, st):
    """Mimic instance.dispatch: get_times bumps counters, lot_done = now+setup+proc+tt."""
    lot.actual_step = st
    lot.processing_time += proc
    lot.transport_time += tt
    p.on_dispatch(NS(current_time=now), None, [lot], None, now + setup + proc + tt)
    return now + setup + proc + tt


def test_clock_starts_at_processing_end_and_checks_processing_start():
    p = CQTPlugin()
    lot = NS(idx=1, part_name="part_3", processing_time=0, transport_time=0)
    s30, s31 = step(30, 31, 7200), step(31)                    # 2 h window 30 -> 31
    done = dispatch(p, lot, now=0, setup=0, proc=1000, tt=300, st=s30)   # ends processing at 1000
    p.on_step_done(NS(current_time=done), lot, s30)            # event at 1300 (incl. transport)
    # next step dispatched at 8000 with 500 s setup -> processing starts 8500
    # deadline = 1000 + 7200 = 8200 -> late by 300 s
    dispatch(p, lot, now=8000, setup=500, proc=100, tt=0, st=s31)
    assert p.segments == 1 and p.violations == 1
    assert abs(p.excess - 300) < 1e-9


def test_on_time_when_setup_fits():
    p = CQTPlugin()
    lot = NS(idx=2, part_name="part_3", processing_time=0, transport_time=0)
    s30, s31 = step(30, 31, 7200), step(31)
    done = dispatch(p, lot, 0, 0, 1000, 300, s30)
    p.on_step_done(NS(current_time=done), lot, s30)
    dispatch(p, lot, 7000, 1000, 100, 0, s31)                  # starts 8000 < 8200
    assert p.segments == 1 and p.violations == 0


def test_skipped_target_and_overlapping_windows():
    p = CQTPlugin()
    lot = NS(idx=3, part_name="part_3", processing_time=0, transport_time=0)
    a, b, c = step(10, 12, 3600), step(11, 13, 3600), step(13)
    d1 = dispatch(p, lot, 0, 0, 100, 0, a)
    p.on_step_done(NS(current_time=d1), lot, a)                # window 10->12, deadline 3700
    d2 = dispatch(p, lot, 200, 0, 100, 0, b)
    p.on_step_done(NS(current_time=d2), lot, b)                # window 11->13, deadline 3900
    dispatch(p, lot, 3800, 0, 100, 0, c)                       # step 12 skipped (sampling)
    assert p.segments == 2 and p.violations == 1               # 10->12 late (3800>3700), 11->13 ok
