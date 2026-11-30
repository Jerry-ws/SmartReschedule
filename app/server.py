"""SmartReschedule shop-floor web app (single plant, in-memory).

  ..\\.venv\\Scripts\\python -m uvicorn app.server:app --port 8000   (run inside SmartReschedule/)
then open http://localhost:8000
"""
from __future__ import annotations

import copy
import pickle
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartreschedule.episode import change_stats, initial_plan  # noqa: E402
from smartreschedule.instance import Job  # noqa: E402
from smartreschedule.packaging import load_packaging, read_raw, build_job, machine_table  # noqa: E402
from smartreschedule.policies import ars, rightshift, weighted  # noqa: E402
from smartreschedule.features import rule_scores  # noqa: E402
from smartreschedule.sim import execute, sequences_from, weighted_tardiness, run_with_windows  # noqa: E402
from smartreschedule.solver import State  # noqa: E402

UNIT = 10                                   # minutes per time unit (time_scale=10)
T0 = datetime(2022, 9, 11, 0, 0)            # earliest in-date of the real order book
STAGE = {"P1": "印刷", "P2": "乾式貼合", "P2b": "二次貼合", "P3": "押出", "P4": "分條", "P5": "製袋"}
CACHE = ROOT / "results" / "cache" / "app_init.pkl"


ZH = {"Printing": "印刷機", "Drylaminasi": "乾式貼合機", "Extrusion": "押出貼合機", "Sliting": "分條機",
      "Bag": "製袋機"}


def zh_name(raw: str) -> str:
    """'M3 Printing B1' -> '印刷機 B1'; 'M14 Bag Making 1' -> '製袋機 1'."""
    parts = raw.split()[1:]
    if not parts:
        return raw
    head = ZH.get(parts[0], parts[0])
    tail = [x for x in parts[1:] if x != "Making"]
    return " ".join([head] + tail)


def clock(t: int) -> str:
    return (T0 + timedelta(minutes=t * UNIT)).strftime("%m/%d %H:%M")


class Plant:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.inst = load_packaging(time_scale=10)
        if CACHE.exists():
            plan = pickle.loads(CACHE.read_bytes())
        else:
            plan = initial_plan(self.inst, 30.0)
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_bytes(pickle.dumps(plan))
        self.now = 0
        self.plan = plan
        self.history: dict = {}
        self.downs: list = []                # (machine, start, est_end, reason)
        self.locked: set = set()             # job ids pinned by the planner
        self.versions = [{"v": 1, "at": clock(0), "by": "系統", "reason": "初始排程", "changed": 0,
                          "kpi": self.kpi(plan), "plan": dict(plan)}]
        self.proposals: dict = {}
        self.log: list = []
        self.rush_count = 0
        self.pending: list = []              # ops of rush orders not yet in a published plan

    # ---------------------------------------------------------------- state helpers
    def windows(self):
        w = {}
        for m, s, e, _ in self.downs:
            w.setdefault(m, []).append((s, e))
        return {m: sorted(v) for m, v in w.items()}

    def executed(self, plan=None):
        plan = plan or self.plan
        assign = {o: v[0] for o, v in plan.items()}
        seq = sequences_from({o: (plan[o][0], self.history.get(o, plan[o][1]), 0) for o in plan}, set(self.history))
        dur = {o: self.inst.options(o)[assign[o]] for o in plan}
        real, info = execute(self.inst, assign, seq, dur, self.windows(), fixed_start=self.history, now=0)
        return real, info

    def kpi(self, plan):
        real = plan
        wt, tt, n = weighted_tardiness(self.inst, real)
        jobs = len(self.inst.jobs)
        return {"otd": round(100 * (jobs - n) / jobs, 1), "late_orders": n, "w_tard_h": round(wt * UNIT / 60),
                "tard_h": round(tt * UNIT / 60), "makespan": clock(max(e for *_, e in real.values()))}

    def advance(self, hours: float):
        real, _ = self.executed()
        self.now += int(hours * 60 / UNIT)
        for o, (m, s, e) in real.items():
            if s < self.now and o not in self.history:
                self.history[o] = s
        # keep finished downtimes: executed() replays history and needs them, otherwise
        # past interruptions vanish and completed ops get shorter after each advance
        self.proposals = {}                  # proposals were computed for the old time
        self.log.append(f"{clock(self.now)} 時間推進 {hours:g} 小時")

    def planner_state(self) -> State:
        real, _ = self.executed()
        fixed = {o: real[o] for o in self.history}
        remaining = [o for o in self.plan if o not in self.history]
        down = [(m, s, e) for m, s, e, _ in self.downs if e > self.now]
        base = {o: self.plan[o] for o in remaining}
        return State(now=self.now, remaining=remaining, fixed=fixed, down=down, base=base)

    # ---------------------------------------------------------------- proposals
    def propose(self, new_ops, lam: float):
        st = self.planner_state()
        st.remaining += [o for o in new_ops if o not in st.remaining]
        lockset = {o for o in st.remaining if o[0] in self.locked and o in st.base}

        def scoped(score_fn):
            def f(rem, X):
                s = score_fn(rem, X)
                return [0.0 if o in lockset else v for o, v in zip(rem, s)]
            return f
        options = {
            "ars": ("局部重排（建議）", ars(scoped(rule_scores), lam_in=lam, name="ars")),
            "full": ("全部重排", weighted(0.01)),
            "keep": ("維持原順序順延", rightshift),
        }
        out = {}
        for key, (label, pol) in options.items():
            t = time.perf_counter()
            d = pol(self.inst, st, new_ops, 4.0, workers=8, locked=frozenset(lockset))
            plan = {o: (self.plan[o][0], self.history[o], self.plan[o][2]) for o in self.history}
            plan.update(d.plan)
            real, info = self.executed(plan)
            cs = change_stats(self.inst, st.base, d.plan, self.now)
            timeout = bool(d.info.get("fallback"))
            if timeout:                           # no solution inside the budget: say so
                label = label + "（逾時，改用保底）"
            out[key] = {"label": label, "plan": plan, "solve_s": round(time.perf_counter() - t, 1),
                        "timeout": timeout, "n_free": d.n_free if key != "keep" else len(new_ops),
                        "n_remaining": len(st.remaining), "rounds": d.rounds,
                        "kpi": {**self.kpi(real), "setup_h": round(info["setup_total"] * UNIT / 60)},
                        "changed": cs["changed"], "near_changed": cs["near_changed"],
                        "reassigned": cs["reassigned"], "changes": self.describe(st.base, d.plan, cs["changed_set"])}
        self.proposals = out
        return {k: {kk: vv for kk, vv in v.items() if kk != "plan"} for k, v in out.items()}

    def describe(self, base, new, changed):
        rows = []
        for o in sorted(changed, key=lambda o: base[o][1]):
            j = self.inst.job[o[0]]
            stage = STAGE[j.attr["routing"].split("-")[o[1]]]
            bm, bs, _ = base[o]
            nm, ns, _ = new[o]
            rows.append({"order": j.name, "stage": stage,
                         "from_m": self.inst.machine_names[bm].split()[0], "to_m": self.inst.machine_names[nm].split()[0],
                         "from_t": clock(bs), "to_t": clock(ns), "near": bs < self.now + 48,
                         "kind": "改機台" if bm != nm else "改順序"})
        return rows

    def accept(self, key: str, reason: str):
        p = self.proposals.get(key)
        if not p:
            raise HTTPException(400, "沒有可接受的方案")
        self.plan = p["plan"]
        self.versions.append({"v": len(self.versions) + 1, "at": clock(self.now), "by": "排程員", "reason": reason,
                              "changed": p["changed"], "kpi": p["kpi"], "plan": dict(self.plan)})
        self.proposals = {}
        self.pending = []
        self.log.append(f"{clock(self.now)} 發佈第 {len(self.versions)} 版（{p['label']}，變動 {p['changed']} 筆）")

    # ---------------------------------------------------------------- views
    def view(self):
        real, info = self.executed()
        inst = self.inst
        prev = self.versions[-2]["plan"] if len(self.versions) > 1 else {}
        machines = []
        for m in range(inst.n_machines):
            ops = sorted([(v[1], v[2], o) for o, v in real.items() if v[0] == m])
            cur = next((x for x in ops if x[0] <= self.now < x[1]), None)
            nxt = next((x for x in ops if x[0] >= self.now), None)
            down = next((d for d in self.downs if d[0] == m and d[1] <= self.now < d[2]), None)
            if down:
                status = "停機"
            elif cur:
                status = "運轉"
            elif nxt and nxt[0] - self.now <= 6:
                status = "換線"
            else:
                status = "待機"
            def op_info(x):
                if not x:
                    return None
                j = inst.job[x[2][0]]
                return {"order": j.name, "stage": STAGE[j.attr["routing"].split("-")[x[2][1]]],
                        "start": clock(x[0]), "end": clock(x[1]),
                        "pct": round(100 * (self.now - x[0]) / max(1, x[1] - x[0])) if x[0] <= self.now else 0}
            machines.append({"id": m, "code": inst.machine_names[m].split()[0], "name": zh_name(inst.machine_names[m]),
                             "status": status, "current": op_info(cur), "next": op_info(nxt),
                             "down_until": clock(down[2]) if down else None})
        bars = []
        for o, (m, s, e) in real.items():
            j = inst.job[o[0]]
            moved = o in prev and o not in self.history and prev[o][0] != self.plan[o][0]
            bars.append({"m": m, "s": s, "e": e, "order": j.name, "stage": STAGE[j.attr["routing"].split("-")[o[1]]],
                         "late": e > j.due and o[1] == len(j.ops) - 1, "done": e <= self.now,
                         "rush": j.id >= 10_000, "moved": moved, "locked": j.id in self.locked})
        orders = []
        for j in inst.jobs:
            last = (j.id, len(j.ops) - 1)
            if last not in real:
                continue                      # rush order waiting for a published plan
            fin = real[last][2]
            nd = sum(1 for k in range(len(j.ops)) if real[(j.id, k)][2] <= self.now)
            orders.append({"id": j.id, "order": j.name, "priority": 6 - j.weight if j.id < 10_000 else 0,
                           "ptype": j.attr["ptype"], "colors": j.attr["colors"], "meters": j.attr["meters"],
                           "routing": "→".join(STAGE[s] for s in j.attr["routing"].split("-")),
                           "release": clock(j.release), "due": clock(j.due), "finish": clock(fin),
                           "late_h": round(max(0, fin - j.due) * UNIT / 60), "progress": f"{nd}/{len(j.ops)}",
                           "locked": j.id in self.locked})
        return {"now": self.now, "now_str": clock(self.now), "unit_min": UNIT, "t0": T0.isoformat(),
                "machines": machines, "bars": bars, "orders": orders,
                "kpi": {**self.kpi(real), "setup_h": round(info["setup_total"] * UNIT / 60)},
                "downs": [{"m": m, "code": inst.machine_names[m].split()[0], "s": s, "e": e, "reason": r,
                           "until": clock(e)} for m, s, e, r in self.downs if e > self.now],
                "versions": [{k: v for k, v in x.items() if k != "plan"} for x in self.versions],
                "log": self.log[-30:], "has_proposal": bool(self.proposals)}


plant = Plant()
app = FastAPI(title="SmartReschedule")
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Advance(BaseModel):
    hours: float


class Breakdown(BaseModel):
    machine: int
    repair_hours: float
    reason: str = "故障"
    lam: float = 1.0


class Rush(BaseModel):
    ptype: int
    meters: int
    due_days: float
    lam: float = 1.0


class Accept(BaseModel):
    key: str
    reason: str = ""


class Lock(BaseModel):
    job: int


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def state():
    with plant.lock:
        return plant.view()


@app.post("/api/advance")
def advance(a: Advance):
    with plant.lock:
        plant.advance(a.hours)
        return plant.view()


@app.post("/api/breakdown")
def breakdown(b: Breakdown):
    with plant.lock:
        end = plant.now + max(1, int(b.repair_hours * 60 / UNIT))
        plant.downs.append((b.machine, plant.now, end, b.reason))
        plant.log.append(f"{clock(plant.now)} {plant.inst.machine_names[b.machine].split()[0]} {b.reason}，預估修復 {b.repair_hours:g} 小時")
        props = plant.propose(plant.pending, b.lam)
        mn = plant.inst.machine_names[b.machine]
        return {"proposals": props, "event": f"{mn.split()[0]} {zh_name(mn)} {b.reason}（預估 {b.repair_hours:g} 小時）"}


@app.post("/api/rush")
def rush(r: Rush):
    with plant.lock:
        mach, routing, ptype, *_ = read_raw()
        routings = {int(x["No"]): str(x["Routing"]).split("-") for _, x in routing.iterrows()}
        pt = {int(x["No"]): x for _, x in ptype.iterrows()}
        if r.ptype not in pt:
            raise HTTPException(400, "產品型號不存在")
        plant.rush_count += 1
        jid = 10_000 + plant.rush_count
        job = build_job(jid, pt[r.ptype], r.meters, plant.now * UNIT, int((plant.now * UNIT) + r.due_days * 1440),
                        5, routings, machine_table(), name=f"RUSH{plant.rush_count:02d}")
        job.ops = [{m: max(1, round(d / UNIT)) for m, d in o.items()} for o in job.ops]
        job.release, job.due = plant.now, plant.now + int(r.due_days * 1440 / UNIT)
        plant.inst.add_job(job)
        new_ops = [(jid, k) for k in range(len(job.ops))]
        plant.log.append(f"{clock(plant.now)} 插單 {job.name}（型號 {r.ptype}，{r.meters:,} m，交期 {clock(job.due)}）")
        plant.pending += new_ops
        props = plant.propose(plant.pending, r.lam)
        return {"proposals": props, "event": f"插單 {job.name}"}


@app.post("/api/accept")
def accept(a: Accept):
    with plant.lock:
        plant.accept(a.key, a.reason)
        return plant.view()


@app.post("/api/lock")
def lock(l: Lock):
    with plant.lock:
        plant.locked ^= {l.job}
        return plant.view()


class Demo(BaseModel):
    lam: float = 1.0


@app.post("/api/demo")
def demo(d: Demo):
    """Scripted scenario for presentations: day 25 (busy period), printing B1 breaks for 12 h."""
    with plant.lock:
        plant.reset()
        plant.advance(600)
        plant.log.append(f"{clock(plant.now)} 載入示範情境")
        m, hours = 2, 12
        end = plant.now + int(hours * 60 / UNIT)
        plant.downs.append((m, plant.now, end, "故障"))
        mn = plant.inst.machine_names[m]
        plant.log.append(f"{clock(plant.now)} {mn.split()[0]} 故障，預估修復 {hours} 小時")
        props = plant.propose([], d.lam)
        return {"proposals": props, "event": f"{mn.split()[0]} {zh_name(mn)} 故障（預估 {hours} 小時）",
                "state": plant.view()}


@app.post("/api/reset")
def reset():
    with plant.lock:
        plant.reset()
        return plant.view()
