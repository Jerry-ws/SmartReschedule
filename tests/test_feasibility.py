"""Every plan a policy publishes must respect the shop's hard constraints."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartreschedule import episode as E  # noqa: E402
from smartreschedule.instance import load_benchmark  # noqa: E402
from smartreschedule.packaging import load_packaging  # noqa: E402
from smartreschedule.policies import make_policies  # noqa: E402


def check(inst, st, plan):
    rem = set(st.remaining)
    assert set(plan) == rem, "every remaining op is scheduled exactly once"
    jobs = inst.job
    for o, (m, s, e) in plan.items():
        assert m in inst.options(o), "machine eligibility"
        assert e - s == inst.options(o)[m], "duration"
        assert s >= st.now and s >= jobs[o[0]].release, "no start in the past / before release"
        if o[1] > 0:
            p = (o[0], o[1] - 1)
            pe = plan[p][2] if p in plan else st.fixed[p][2]
            assert s >= pe + inst.lag, "job precedence + transport"
    by = {}
    for o, (m, s, e) in plan.items():
        by.setdefault(m, []).append((s, e, o))
    for m, lst in by.items():
        lst.sort()
        for (s1, e1, a), (s2, e2, b) in zip(lst, lst[1:]):
            assert s2 >= e1 + inst.setup_time(m, a, b), "no overlap incl. setup"
        for mm, ds, de in st.down:
            if mm == m:
                for s, e, _ in lst:
                    assert e <= max(ds, st.now) or s >= de, "no work during known downtime"


@pytest.mark.parametrize("name", ["mk01", "packaging"])
@pytest.mark.parametrize("pol", ["rightshift", "full", "matchup", "ars_rule", "weighted_l1"])
def test_policies_feasible(name, pol):
    inst = load_benchmark(name) if name != "packaging" else load_packaging(time_scale=10)
    init = E.initial_plan(inst, 5.0 if name == "packaging" else 2.0)
    C0 = max(e for *_, e in init.values())
    policy = make_policies()[pol]
    seen = []

    def wrapped(i, st, new_ops, budget, workers=4, seed=0):
        d = policy(i, st, new_ops, budget, workers=workers, seed=seed)
        check(i, st, d.plan)
        seen.append(1)
        return d

    E.run_episode(inst, init, C0, wrapped, E.Scenario(n_breakdowns=2, n_rush=1, severity=0.05), 3,
                  0.5, workers=4)
    assert seen, "at least one re-planning decision was checked"


@pytest.mark.parametrize("pol", ["ars_rule", "full"])
def test_locked_ops_never_change(pol):
    """Ops the planner locked keep their machine and machine predecessor (hard, not a score)."""
    inst = load_benchmark("mk01")
    init = E.initial_plan(inst, 2.0)
    C0 = max(e for *_, e in init.values())
    policy = make_policies()[pol]
    seen = []

    def wrapped(i, st, new_ops, budget, workers=4, seed=0):
        jobs = sorted({o[0] for o in st.base})[:3]
        locked = frozenset(o for o in st.base if o[0] in jobs)
        d = policy(i, st, new_ops, budget, workers=workers, seed=seed, locked=locked)
        check(i, st, d.plan)
        changed = E.change_stats(i, st.base, d.plan, st.now)["changed_set"]
        assert not (set(changed) & locked), "a locked op was re-assigned or re-sequenced"
        seen.append(1)
        return d

    E.run_episode(inst, init, C0, wrapped, E.Scenario(n_breakdowns=2, n_rush=1, severity=0.1), 3,
                  0.5, workers=4)
    assert seen


def test_advance_keeps_past_downtime():
    """Advancing the clock must not erase a finished downtime from the executed history."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from server import Plant  # noqa: E402

    p = Plant()
    real, _ = p.executed()
    o, (m, s, e) = min(real.items(), key=lambda kv: kv[1][1])
    p.downs.append((m, s + 1, s + 11, "test"))
    end_before = p.executed()[0][o][2]
    assert end_before >= e + 10, "the downtime interrupts the op"
    p.advance((s + 20 + (end_before - s)) * 10 / 60)     # well past the downtime and the op
    assert p.executed()[0][o][2] == end_before, "finished op got shorter after advance"
