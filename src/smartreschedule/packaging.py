"""Flexible-packaging plant (Tarigan 2025, Mendeley Data, DOI 10.17632/h66hb89k6z.1, CC BY 4.0).

What the raw data gives
-----------------------
15 machines (3 printing, 3 dry lamination, 2 extrusion, 5 slitting, 2 bag making) with a
minimum speed (m/min), a speed ratio and one setup time per machine; 7 routings; 26 product
types (film width class, number of colours, routing); 59 orders (priority, product type,
running meters, in-date, deadline).

What we ADD (documented assumptions, all in minutes, 24/7 operation in three 8 h shifts)
--------------------------------------------------------------------------------------
* processing time = running meters / (speed_factor x MinSpeed x Ratio Speed). The column is
  the MINIMUM line speed; with speed_factor = 1 the order book needs ~53 days of pure
  slitting inside a 65-day window (almost every order late under any rule), so the
  default nominal speed is 1.5 x MinSpeed (sensitivity: speed_factor in {1.0, 1.25, 1.5})
* printing eligibility: number of colours <= machine colour stations (7 or 9)
* sequence-dependent setup built from the per-machine setup time S_m:
    same product type           -> 0.2 S_m   (cleaning / roll change)
    printing, otherwise         -> S_m + 10 min per colour of difference
    other stages, width changes -> S_m
    other stages, same width    -> 0.4 S_m
* transport between consecutive stages: 30 min
* priority 1 is the most urgent: weight = 6 - priority
* release = in-date, due = end of the deadline day, time 0 = earliest in-date
Raw data has no breakdown log, so failures are simulated (see sim.py) and varied in the
sensitivity analysis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .instance import ROOT, Instance, Job

RAW = ROOT / "data" / "raw"
STAGE_MACHINES = {"P1": [0, 1, 2], "P2": [3, 4, 5], "P2b": [3, 4, 5], "P3": [6, 7],
                  "P4": [8, 9, 10, 11, 12], "P5": [13, 14]}
DAY = 1440


def _sheet(name: str) -> pd.DataFrame:
    df = pd.read_excel(RAW / f"{name}.xlsx", header=1)
    return df.dropna(how="all")


def _day(x) -> int:
    """Excel serial day number, whether pandas parsed the cell as a date or a number."""
    if isinstance(x, pd.Timestamp):
        return int((x - pd.Timestamp("1899-12-30")).days)
    return int(x)


def read_raw():
    mach = _sheet("1-Machine")
    routing = _sheet("3-Routing")
    ptype = _sheet("5-Product Type")
    orders = _sheet("6-Data Order")
    for c in ("InDate", "Deadline"):
        orders[c] = orders[c].map(_day)
    width = pd.read_excel(RAW / "4-Width.xlsx", sheet_name="4-Width", header=1).dropna(how="all")
    return mach, routing, ptype, orders, width


def machine_table() -> pd.DataFrame:
    mach = read_raw()[0]
    mach = mach.rename(columns={"Machine Name": "name", "Code": "code", "Color": "colors",
                                "MinSpeed": "speed", "Ratio Speed": "ratio", "SetupTime": "setup"})
    mach["colors"] = mach["colors"].fillna(0).astype(int)
    return mach.reset_index(drop=True)


def make_setup_fn(mach: pd.DataFrame):
    S = mach["setup"].astype(int).tolist()
    printing = {0, 1, 2}

    def setup(m: int, prev: dict | None, nxt: dict) -> int:
        if prev is None:
            return S[m]
        if prev["ptype"] == nxt["ptype"]:
            return int(round(0.2 * S[m]))
        if m in printing:
            return S[m] + 10 * abs(prev["colors"] - nxt["colors"])
        return S[m] if prev["width"] != nxt["width"] else int(round(0.4 * S[m]))
    return setup


def build_job(jid: int, ptype_row, meters: float, release: int, due: int, weight: int,
              routings: dict[int, list[str]], mach: pd.DataFrame, name: str,
              stage_map: dict | None = None, speed_factor: float = 1.5) -> Job:
    colors, width_cls, rt = int(ptype_row["Jumlah Warna"]), int(ptype_row["Lebar Bahan"]), int(ptype_row["Routing"])
    ops = []
    for stage in routings[rt]:
        opt = {}
        for m in (stage_map or STAGE_MACHINES)[stage]:
            r = mach.loc[m]
            if stage == "P1" and colors > r["colors"]:
                continue
            opt[m] = max(1, int(round(meters / (speed_factor * r["speed"] * r["ratio"]))))
        ops.append(opt)
    return Job(id=jid, ops=ops, release=release, due=due, weight=weight, name=name,
               attr={"ptype": int(ptype_row["No"]), "colors": colors, "width": width_cls,
                     "meters": int(meters), "routing": "-".join(routings[rt])})


def load_packaging(time_scale: int = 1, speed_factor: float = 1.5) -> Instance:
    """The real 59-order case. ``time_scale`` > 1 divides all times (coarser, faster CP)."""
    mach, routing, ptype, orders, _ = read_raw()
    mach = machine_table()
    routings = {int(r["No"]): str(r["Routing"]).split("-") for _, r in routing.iterrows()}
    pt = {int(r["No"]): r for _, r in ptype.iterrows()}
    t0 = int(orders["InDate"].min())
    jobs = []
    for i, o in orders.reset_index(drop=True).iterrows():
        rel = (int(o["InDate"]) - t0) * DAY
        due = (int(o["Deadline"]) - t0 + 1) * DAY
        jobs.append(build_job(i, pt[int(o["Tipe Produk"])], float(o["Running Meter"]), rel, due,
                              6 - int(o["Prioritas"]), routings, mach, name=f"SO{int(o['No']):03d}",
                              speed_factor=speed_factor))
    inst = Instance(name="packaging", n_machines=len(mach), jobs=jobs,
                    machine_names=[f"{c} {n}" for c, n in zip(mach["code"], mach["name"])],
                    lag=30, setup=make_setup_fn(mach), shift_len=8 * 60, time_unit="min")
    return rescale(inst, time_scale) if time_scale > 1 else inst


def rescale(inst: Instance, k: int) -> Instance:
    base = inst.setup
    for j in inst.jobs:
        j.ops = [{m: max(1, int(round(d / k))) for m, d in o.items()} for o in j.ops]
        j.release, j.due = j.release // k, j.due // k
    inst.lag = max(0, inst.lag // k)
    inst.shift_len = max(1, inst.shift_len // k)
    inst.setup = (lambda m, p, n: int(round(base(m, p, n) / k))) if base else None
    inst.time_unit = f"{k} min"
    return inst


def generate_orders(n_orders: int, seed: int, horizon_days: int | None = None,
                    machine_copies: int = 1, time_scale: int = 1, speed_factor: float = 1.5) -> Instance:
    """Data-driven generator: orders are resampled from the empirical distribution of the
    real plant (product mix, running meters, lead time, priority). ``machine_copies`` > 1
    duplicates every machine to mimic a larger plant. Load is kept comparable to the real
    case by scaling the arrival window with n_orders / (59 x machine_copies)."""
    mach, routing, ptype, orders, _ = read_raw()
    mach = machine_table()
    if machine_copies > 1:
        mach = pd.concat([mach] * machine_copies, ignore_index=True)
    routings = {int(r["No"]): str(r["Routing"]).split("-") for _, r in routing.iterrows()}
    pt = {int(r["No"]): r for _, r in ptype.iterrows()}
    rng = np.random.default_rng(seed)
    real_span = int(orders["InDate"].max() - orders["InDate"].min()) + 1
    span = horizon_days or max(real_span, int(round(real_span * n_orders / (59 * machine_copies))))
    lead = (orders["Deadline"] - orders["InDate"]).to_numpy()
    meters = np.log(orders["Running Meter"].to_numpy(float))
    jobs = []
    stage = {s: [m + 15 * c for c in range(machine_copies) for m in ms] for s, ms in STAGE_MACHINES.items()}
    for i in range(n_orders):
        row = orders.iloc[rng.integers(len(orders))]
        rel = int(rng.integers(span)) * DAY
        due = rel + (int(rng.choice(lead)) + 1) * DAY
        mtr = float(np.exp(rng.normal(meters.mean(), meters.std())))
        jobs.append(build_job(i, pt[int(row["Tipe Produk"])], mtr, rel, due, 6 - int(row["Prioritas"]),
                              routings, mach, name=f"G{i + 1:04d}", stage_map=stage,
                              speed_factor=speed_factor))
    names = [f"{c}{'' if machine_copies == 1 else '-' + str(k // 15 + 1)} {n}"
             for k, (c, n) in enumerate(zip(mach["code"], mach["name"]))]
    setup_base = make_setup_fn(machine_table())
    inst = Instance(name=f"pack-g{n_orders}-x{machine_copies}-s{seed}", n_machines=len(mach), jobs=jobs,
                    machine_names=names, lag=30, setup=lambda m, p, n: setup_base(m % 15, p, n),
                    shift_len=8 * 60, time_unit="min")
    return rescale(inst, time_scale) if time_scale > 1 else inst
