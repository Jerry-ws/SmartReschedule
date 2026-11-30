# SmartReschedule — Local Repair When a Machine Breaks Down

[中文](README.md)

When a machine breaks down or a rush order arrives, a plant usually has two options: reschedule everything (good due dates, but the shop floor gets reshuffled) or push everything back (a stable floor, but worse due dates).

**ARS** (Adaptive Repair Scope) repairs only the part that needs repairing. It picks the operations hit by the disruption and lets CP-SAT reschedule only those; every other operation keeps its machine and its order. If some orders are still late, the scope grows automatically.

## Method

```mermaid
flowchart TD
    A["Machine down<br/>or rush order"] --> B["<b>Pick scope</b><br/>affected<br/>operations"]
    B --> C["<b>CP-SAT repair</b><br/>only the scope<br/>may change"]
    C --> D{"Orders<br/>still late?"}
    D -- yes --> E["<b>Grow scope</b><br/>add operations<br/>of late orders"]
    E --> C
    D -- no --> F["Publish new plan"]
```

- **Pick scope**: a rule selects the operations to repair: those on the broken machine or starting soon during the downtime, those of orders that would be late under a plain right shift and start soon, those on other machines that could take over the broken machine's work, and those competing with the rush order for a machine. The rush order itself is always in scope.
- **CP-SAT repair**: operations in scope may change machine and order. Operations outside keep their machine and order and can only move earlier or later in time.
- **Grow scope**: if orders are still late, add their operations and the operations on the machines they use, then solve again, for up to 3 rounds. The first round gets half of the time budget.

### CP-SAT objective

```
cost = Σ order weight × tardiness + λ × changes
```

| Term | Meaning |
|---|---|
| tardiness | how far an order finishes past its due date |
| changes | operations that move to another machine or change order; changes closer to now weigh more: e^(−time from now ÷ 2 shifts) |
| λ | weight on changes. ARS uses 0.3; full rescheduling uses 0.01, so changes only break ties |

Every method starts its search from the right-shift plan, so even when time runs out it is never worse than pushing everything back.

### Learned versions

Two versions with LightGBM were also tried:

- **Predict the scope operation by operation**: the model decides which operations go into the scope. Mean weighted tardiness came out 15% higher than the rule version, so it was dropped.
- **Pick a repair action per event**: predict the best of 8 actions (right shift, ARS, four match-up windows, a soft scope, full rescheduling). On the test scenarios it made 11% fewer changes than rule-based ARS (p = 0.003), with no difference in tardiness (p = 0.23).

## Data

- **Brandimarte (1993) benchmark**: MK01, 04, 06, 08, 09 and 10, with 10–20 orders, 6–15 machines and 55–240 operations each.
- **Test scenarios**: each has 3 machine breakdowns, 1 rush order and about ±10% noise on processing times. The median repair time is 10% of the original makespan; the actual repair time varies, and the scheduler only knows the median. 15 scenarios per instance.
- The test scenarios (seeds 100–114) were never used for training or tuning (training used 0–15, tuning 200–207).
- **Flexible packaging plant**: public data from a real plant, 15 machines (printing, dry lamination, extrusion, slitting, bag making) and 59 orders, run on 10 scenarios (4 breakdowns and 1 rush order each).

## Results

6 instances × 15 test scenarios, 90 pairs. All methods see the same breakdowns, rush orders and processing noise, with 1 s of solver time per event:

| ARS vs | Weighted tardiness | Changed operations | Changes within the current shift |
|---|---|---|---|
| Full rescheduling | +2.7% (not significant) | **−47%** | **−28%** |
| Two-stage (fewest late, then fewest changes) | 0% (not significant) | **−41%** | −11% (not significant) |
| Classic match-up | 0% (not significant) | **−11%** | **−20%** |
| Weighted stability (λ = 1) | **−6.7%** | **−23%** | +50% (more) |
| Right shift | **−37%** | — | — |

Percentages: the relative change in each of the 90 pairs, median (pairs where the other method made zero changes are left out). Bold: Wilcoxon signed-rank test p < 0.05.

![Test results](docs/img/mk_results_en.png)

- In short: tardiness on par with full rescheduling, with almost half as many changes on the floor and 28% fewer changes in the current shift.
- Weighted stability with λ = 1 protects the current shift best but has more tardiness; ARS has less tardiness and fewer changes overall, at the cost of more changes in the current shift.
- Right shift changes nothing, but its weighted tardiness is higher (ARS is 37% lower).
- Packaging plant (10 scenarios): on average 58% fewer changes than full rescheduling and 8% more weighted tardiness; neither is significant.

<details>
<summary>Mean of every method (90 runs)</summary>

| Method | Weighted tardiness | Late orders | Changed ops | Changes in current shift | Machine changes | Mean solve time (s) |
|---|---|---|---|---|---|---|
| **ARS** (this project) | 1450 | 11.9 | 71 | 11.4 | 12.5 | 0.7 |
| ARS, learned scope per operation | 1668 | 12.1 | 96 | 8.3 | 17.8 | 0.6 |
| Full rescheduling | 1463 | 11.4 | 148 | 14.3 | 37.3 | 0.8 |
| Two-stage | 1476 | 11.8 | 126 | 11.6 | 22.1 | 1.6 |
| Classic match-up | 1441 | 11.8 | 77 | 12.8 | 13.6 | 0.7 |
| Weighted stability λ = 0.3 | 1469 | 11.6 | 133 | 11.9 | 30.8 | 0.8 |
| Weighted stability λ = 1 | 1539 | 11.9 | 115 | 8.3 | 21.0 | 0.8 |
| Weighted stability λ = 3 | 1726 | 12.5 | 82 | 4.5 | 12.6 | 0.8 |
| Right shift | 2264 | 13.9 | 0 | 0 | 0 | 0.1 |

Raw data: `results/eval_mk.csv`; tests per instance: `results/eval_mk_paired_ars_rule.csv`.
</details>

## Scheduling app

A FastAPI production-scheduling web app on the packaging plant data:

- production board, Gantt chart, dispatch list, plan versions
- after logging a breakdown or rush order, it computes local repair, full rescheduling and right shift side by side
- orders can be locked (material already prepared), so no method moves them

![Scheduling app](docs/img/app.png)

```powershell
pip install -r requirements.txt
python -m uvicorn app.server:app --port 8011
```

Open http://localhost:8011 and press 示範情境 (demo scenario) at the top right. The solver has a time limit, so results vary slightly between runs. The app interface is in Chinese.

## Limitations

- MK is a benchmark, not a real plant; the breakdown, rush-order and noise distributions are assumed.
- The packaging plant has only 10 scenarios and none of its results is significant; the data has no breakdown records, so breakdowns and setup times are assumed.
- Compared with weighted stability at λ = 1, ARS makes more changes in the current shift.
- Simulation only; not yet used on a real line.

## Reproduce

```powershell
pip install -r requirements.txt
python -m pytest -q tests                     # unit tests
python experiments/run_eval.py mk             # main test (90 runs)
python experiments/analyze.py results/eval_mk.csv --target ars_rule
python experiments/plot_readme.py results/eval_mk.csv docs/img/mk_results_en.png en
```

`run_eval.py mk` also runs the learned version, which needs trained models first: `make_labels.py` → `train_models.py` (per operation) and `make_event_data.py` → `train_selector.py` (per event); usage is at the top of each script.

Main code: `src/smartreschedule/solver.py` (CP-SAT model), `policies.py` (ARS and baselines), `selector.py` (learned version), `sim.py` (shop-floor execution), `app/` (web app).

## Data sources

- Brandimarte, P. (1993). Routing and scheduling in a flexible job shop by tabu search. *Annals of Operations Research*, 41, 157–183.
- Tarigan, M. (2025). *Data for Flexible Packaging Scheduling*. Mendeley Data, DOI 10.17632/h66hb89k6z.1, CC BY 4.0
