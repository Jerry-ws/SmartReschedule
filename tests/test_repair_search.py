"""Behavioural checks for the execution-scored experimental repair policy."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartreschedule.episode import change_stats
from smartreschedule.instance import Instance, Job
from smartreschedule.repair_search import repair_search
from smartreschedule.solver import State
from smartreschedule.sim import dispatch
from test_feasibility import check


def test_moves_critical_work_off_down_machine():
    inst = Instance("repair", 2, [Job(0, [{0: 10, 1: 5}], due=5)])
    st = State(0, [(0, 0)], {}, [(0, 0, 10)], {(0, 0): (0, 0, 10)})
    d = repair_search()(inst, st, [], 0.2)
    check(inst, st, d.plan)
    assert d.plan[(0, 0)] == (1, 0, 5)
    assert d.info["end_cost"] < d.info["start_cost"]


def test_locked_predecessor_is_preserved():
    inst = Instance("repair", 2, [Job(0, [{0: 10, 1: 5}], due=5),
                                Job(1, [{0: 2}], due=50)])
    base = {(0, 0): (0, 0, 10), (1, 0): (0, 10, 12)}
    st = State(0, list(base), {}, [(0, 0, 10)], base)
    d = repair_search()(inst, st, [], 0.2, locked={(1, 0)})
    check(inst, st, d.plan)
    assert (1, 0) not in change_stats(inst, base, d.plan, 0)["changed_set"]
    assert d.plan[(0, 0)][0] == 0  # moving its predecessor would break the commitment


def test_in_progress_work_and_rush_precedence_survive_search():
    inst = Instance("repair", 2, [Job(0, [{0: 5}, {0: 4, 1: 3}], due=10),
                                Job(10000, [{0: 2, 1: 2}, {1: 2}], release=3, due=8)])
    base = {(0, 1): (0, 5, 9)}
    st = State(3, [(0, 1), (10000, 0), (10000, 1)], {(0, 0): (0, 0, 5)}, base=base)
    d = repair_search()(inst, st, [(10000, 0), (10000, 1)], 0.2)
    check(inst, st, d.plan)
    for o, (mm, s, e) in d.plan.items():
        assert mm != 0 or s >= 5
    assert d.info["end_cost"] <= d.info["start_cost"]


def test_zero_budget_returns_complete_feasible_incumbent():
    inst = Instance("repair", 1, [Job(0, [{0: 3}], due=2)])
    st = State(0, [(0, 0)], {}, base={(0, 0): (0, 0, 3)})
    d = repair_search()(inst, st, [], 0)
    check(inst, st, d.plan)
    assert d.info["evaluations"] == 1


@pytest.mark.parametrize("name", ["mk01", "mk06", "packaging"])
def test_episode_outputs_respect_fixed_work_and_constraints(name):
    from smartreschedule import episode
    from smartreschedule.instance import load_benchmark
    from smartreschedule.packaging import load_packaging

    inst = load_packaging(time_scale=10) if name == "packaging" else load_benchmark(name)
    init = dispatch(inst, inst.ops(), {}, 0, [])
    inner = repair_search()
    decisions = []

    def policy(i, st, new_ops, budget, **kw):
        d = inner(i, st, new_ops, budget, **kw)
        check(i, st, d.plan)
        for mm, s, e in d.plan.values():
            for fm, fs, fe in st.fixed.values():
                if mm == fm:
                    assert e <= fs or s >= fe
        assert d.info["end_cost"] <= d.info["start_cost"]
        decisions.append(d)
        return d

    episode.run_episode(inst, init, max(v[2] for v in init.values()), policy,
                        episode.Scenario(n_breakdowns=2, n_rush=1), 300, 0.05, workers=1)
    assert decisions
