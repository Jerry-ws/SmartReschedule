"""Problem data: jobs, operations, machines, setups, due dates.

An Instance is immutable during an episode except that rush orders can append jobs
(``Instance.add_job``). Every operation is addressed by a tuple ``(job_id, op_index)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "benchmarks"

OpKey = tuple[int, int]


@dataclass
class Job:
    id: int
    ops: list[dict[int, int]]          # per operation: {machine: duration}
    release: int = 0
    due: int = 0
    weight: int = 1
    attr: dict = field(default_factory=dict)   # product attributes used by setup rules
    name: str = ""

    def twk(self) -> float:
        """Total work content using the mean duration over eligible machines."""
        return sum(sum(o.values()) / len(o) for o in self.ops)

    def min_work(self) -> int:
        return sum(min(o.values()) for o in self.ops)


@dataclass
class Instance:
    name: str
    n_machines: int
    jobs: list[Job]
    machine_names: list[str] = field(default_factory=list)
    lag: int = 0                                   # transport time between consecutive ops
    setup: Callable[[int, dict | None, dict], int] | None = None   # (machine, prev attr, next attr)
    shift_len: int = 8                             # length of one shift in time units
    time_unit: str = "unit"

    def __post_init__(self):
        if not self.machine_names:
            self.machine_names = [f"M{m + 1}" for m in range(self.n_machines)]

    @property
    def job(self) -> dict[int, Job]:
        return {j.id: j for j in self.jobs}

    def ops(self) -> list[OpKey]:
        return [(j.id, k) for j in self.jobs for k in range(len(j.ops))]

    def options(self, key: OpKey) -> dict[int, int]:
        return self.job[key[0]].ops[key[1]]

    def has_setup(self) -> bool:
        return self.setup is not None

    def setup_time(self, m: int, prev: OpKey | None, nxt: OpKey) -> int:
        if self.setup is None:
            return 0
        jp = self.job[prev[0]].attr if prev is not None else None
        return int(self.setup(m, jp, self.job[nxt[0]].attr))

    def mean_p(self) -> float:
        d = [v for j in self.jobs for o in j.ops for v in o.values()]
        return float(np.mean(d))

    def load_lb(self) -> float:
        """Simple makespan lower bound: max(total min work / machines, longest job)."""
        tot = sum(j.min_work() for j in self.jobs)
        return max(tot / self.n_machines, max(j.min_work() + j.release for j in self.jobs))

    def add_job(self, job: Job) -> None:
        self.jobs.append(job)


# --------------------------------------------------------------------------------------
# Brandimarte-format reader (also Hurink / Dauzere-Peres files, same format)
# --------------------------------------------------------------------------------------
def find_benchmark(name: str) -> Path:
    for p in BENCH.rglob(f"{name}.txt"):
        return p
    for p in BENCH.rglob(f"{name}.fjs"):
        return p
    raise FileNotFoundError(name)


def read_fjs(path: Path | str) -> tuple[int, list[list[dict[int, int]]]]:
    lines = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    n_jobs, n_m = int(lines[0][0]), int(float(lines[0][1]))
    jobs = []
    for line in lines[1:1 + n_jobs]:
        v = list(map(int, line))
        n_ops, i, ops = v[0], 1, []
        for _ in range(n_ops):
            k = v[i]; i += 1
            opt = {}
            for _ in range(k):
                m, d = v[i] - 1, v[i + 1]; i += 2
                opt[m] = d
            ops.append(opt)
        jobs.append(ops)
    return n_m, jobs


def dyn_instance(n_j: int, n_m: int, op_per_job: int, util: float, seed: int, k_lo=2.5, k_hi=4.0,
                 low=1, high=99) -> Instance:
    """Dynamic-arrival FJSP with a controlled shop load (dynamic job-shop literature style).

    Operations follow the SD2 distribution (eligible on U{1..n_m} machines, durations
    U[low, high]). Jobs arrive as a Poisson stream whose rate gives the target utilisation
    util = (arrival rate x mean work per job) / n_m, with work at each op's fastest eligible
    machine. Due date d_j = r_j + k_j x W_j (W_j = that work, k_j ~ U(k_lo, k_hi); TWK-style,
    schedule-independent). util < 1 gives a loaded but feasible shop instead of the
    everything-is-late regime of all-jobs-at-time-0 instances.
    """
    rng = np.random.default_rng(seed)
    jobs = []
    for j in range(n_j):
        ops = []
        for _ in range(op_per_job):
            k = int(rng.integers(1, n_m + 1))
            ms = rng.choice(n_m, size=k, replace=False)
            ops.append({int(m): int(rng.integers(low, high + 1)) for m in ms})
        jobs.append(Job(id=j, ops=ops, weight=int(rng.choice([1, 2, 3])), name=f"J{j + 1}"))
    work = np.mean([j.min_work() for j in jobs])      # flexible shop: work at the fastest machine
    gap = work / (util * n_m)
    t = 0.0
    for j in jobs:
        j.release = int(round(t))
        j.due = int(round(j.release + rng.uniform(k_lo, k_hi) * j.min_work()))
        t += rng.exponential(gap)
    inst = Instance(name=f"dyn-{n_j}-{n_m}-{op_per_job}-{int(round(util * 100))}-{seed}", n_machines=n_m, jobs=jobs)
    inst.shift_len = max(4, int(round(8 * inst.mean_p() / 6)))
    return inst


def twk_due_dates(inst: Instance, rng: np.random.Generator, lo=0.6, hi=1.4) -> None:
    """Schedule-independent due dates.

    d_j = r_j + TWK_j + u_j * max(0, L - TWK_j),  u_j ~ U(lo, hi),  L = 1.2 * load lower bound.
    Uses only instance data (never a schedule), so tardiness is not a disguised measure of
    deviation from some reference plan.
    """
    L = 1.2 * inst.load_lb()
    for j in inst.jobs:
        t = j.twk()
        j.due = int(round(j.release + t + rng.uniform(lo, hi) * max(0.0, L - t)))


def load_benchmark(name: str, seed: int = 0, weights=(1, 2, 3)) -> Instance:
    n_m, ops = read_fjs(find_benchmark(name))
    rng = np.random.default_rng(10_000 + seed)
    jobs = [Job(id=i, ops=o, weight=int(rng.choice(weights)), name=f"J{i + 1}") for i, o in enumerate(ops)]
    inst = Instance(name=name, n_machines=n_m, jobs=jobs, shift_len=max(4, int(round(8 * np.mean(
        [v for j in jobs for o in j.ops for v in o.values()]) / 6))))
    twk_due_dates(inst, rng)
    return inst


def sd2_instance(n_j: int, n_m: int, op_per_job: int, seed: int, low=1, high=99) -> Instance:
    """FJSP instance from the SD2 distribution used by L-RHO (Li et al., ICLR 2025):
    every operation is eligible on U{1..n_m} random machines with durations U[low, high]."""
    rng = np.random.default_rng(seed)
    jobs = []
    for j in range(n_j):
        ops = []
        for _ in range(op_per_job):
            k = int(rng.integers(1, n_m + 1))
            ms = rng.choice(n_m, size=k, replace=False)
            ops.append({int(m): int(rng.integers(low, high + 1)) for m in ms})
        jobs.append(Job(id=j, ops=ops, weight=int(rng.choice([1, 2, 3])), name=f"J{j + 1}"))
    inst = Instance(name=f"sd2-{n_j}-{n_m}-{op_per_job}-{seed}", n_machines=n_m, jobs=jobs)
    inst.shift_len = max(4, int(round(8 * inst.mean_p() / 6)))
    twk_due_dates(inst, rng)
    return inst
