# SmartReschedule — Local Repair When a Machine Breaks Down

[中文](README.md)

When a machine breaks down or a rush order arrives, a plant usually has two options: reschedule everything (good due dates, but the shop floor gets reshuffled) or push everything back (a stable floor, but worse due dates).

**ARS** (Adaptive Repair Scope) repairs only the part that needs repairing. It picks the operations hit by the disruption and lets CP-SAT reschedule only those; every other operation keeps its machine and its order. If some orders are still late, the scope grows automatically.

**LightGBM repair selector**: at each breakdown a model picks one of 8 repair actions, cutting changes by another 11% compared with ARS.

On 90 test scenarios of the Brandimarte benchmark, ARS shows no significant difference in tardiness from full rescheduling, but changes 47% fewer operations and makes 28% fewer changes in the current shift.

## Method

```mermaid
flowchart TD
    A["Machine down<br/>or rush order"] --> B["<b>Pick scope</b><br/>affected<br/>operations"]
    B --> C["<b>CP-SAT repair</b><br/>only the scope<br/>may change"]
    C --> D{"Still late and<br/>worth another<br/>round?"}
    D -- yes --> E["<b>Grow scope</b><br/>add operations<br/>of late orders"]
    E --> C
    D -- no --> F["Publish the<br/>best plan so far"]
```

**Scope rules** ("starting soon" means within a few average operation times):

| Which operations | Why |
|---|---|
| Planned on the broken machine during the downtime | The machine is down, so the original plan cannot run |
| On the broken machine and starting right around the repair | They get pushed back by the delayed work |
| Of orders that would be late under a plain right shift and start soon | Due-date risk, so handle them first |
| On machines that can take over the broken machine's work, starting soon | They may need to make room for that work |
| Sharing a machine with the rush order, starting soon | Their order may need to change so the rush order fits in |
| The rush order itself | It must be scheduled |

The selected operations form the first repair scope. Then:

- **CP-SAT repair**: operations in scope may change machine and order. Operations outside keep their machine and order and can only move earlier or later in time.
- **Grow scope**: if orders are still late, take some of their operations and of the operations on the machines they use (25% more per round, at least 5), add them to the scope and solve again. The first round gets half of the time budget and each later round a quarter. The search stops and publishes the best plan so far as soon as no order is late, 3 rounds are done, the time is used up, there are no operations left to add, a round brings no improvement, or tardiness improves by less than 1%.

### CP-SAT objective

```
cost    = Σ_j w_j × T_j + λ × changes

T_j     = max(0, C_j − d_j)
changes = Σ_o φ_o × p̄ × [o moved to another machine] + Σ_(a,b) φ_b × p̄ × [a and b no longer in the original order]
φ_o     = exp(−max(0, S_o − t) / 2L)
```

| Symbol | Meaning |
|---|---|
| C_j, d_j, w_j | completion time, due date and weight of order j |
| T_j | tardiness of order j |
| (a, b) | two operations that were back to back on the same machine in the published plan |
| S_o, t, L | planned start of operation o, current time, length of one shift |
| φ_o | time weight: a change closer to now costs more |
| p̄ | mean processing time, so that changes and tardiness are in the same units |
| λ | weight on changes. ARS uses 0.3; full rescheduling uses 0.01, so tardiness dominates and changes carry only a small weight |

Every method uses the right-shift plan as its search starting point; if the solver finds no plan in time, the right-shift plan is published as a fallback.

### Adding LightGBM

Rule-based ARS handles every breakdown the same way. Some breakdowns only need a right shift, others need a wide repair, so two LightGBM approaches were tried:

- **Scope predictor (per operation)**: the model replaces the rules and decides, operation by operation, what goes into the scope. It did worse than the rules (see Results) and was dropped.
- **Repair selector (per event)**: when a breakdown happens, the model looks at features of the event (how long the machine is down, how many operations are affected, how many orders would be late, and so on) and picks one of 8 actions: right shift, rule-based ARS, four match-up windows of different size, a soft scope, or full rescheduling.
  - Training: at every breakdown in the training scenarios, all 8 actions are actually solved and their tardiness and changes recorded; the model learns which action gives the lowest "tardiness + 0.3 × p̄ × changes".

## Data and experiment design

- **Brandimarte (1993) benchmark**: MK01, 04, 06, 08, 09 and 10, with 10–20 orders, 6–15 machines and 55–240 operations each.
- **Test scenarios**: each has 3 machine breakdowns, 1 rush order and about ±10% noise on processing times. The median repair time is 10% of the original makespan; the actual repair time varies, and the scheduler only knows the median. A rush order is a copy of an existing order with weight 3, due at its arrival time plus 1.5 times its work content. 15 scenarios per instance.
- The test scenarios (seeds 100–114) were never used for training or tuning (training used 0–15, tuning 200–207).
- **Flexible packaging plant**: public data from a real plant, 15 machines (printing, dry lamination, extrusion, slitting, bag making) and 59 orders, run on 10 scenarios (4 breakdowns and 1 rush order each). Setup times depend on the previous product (a different number of colours or film width takes longer); this part is an assumption built from the data.
- **Larger instances**: MK13–15 (231–284 operations) and a 100-order case generated from the packaging plant's order distribution (406 operations), 10 scenarios each.

A few choices that keep the comparison fair:

- **What the scheduler sees is not what happens on the floor**: CP-SAT only knows nominal processing times and the estimated repair time. The simulated floor runs with the true processing and repair times; an operation interrupted by a breakdown resumes after the repair but needs a new setup. All results come from the executed schedule, not from the planned one.
- **Due dates do not depend on any schedule**: they come from each order's own work content (TWK rule: arrival + work content + a random allowance). An early version used "completion time in the original plan + allowance", which ties tardiness to how much a plan changes, so it was replaced.
- **Same random numbers**: within a scenario, every method sees exactly the same breakdown times, repair times, rush orders and processing noise.

## Results

6 instances × 15 test scenarios, 90 pairs. All methods see the same breakdowns, rush orders and processing noise. Each repair gets 1 s of solver time; the two-stage method gets 1 s per stage; when the solver finds no plan, up to 2 more seconds go into a fallback plan:

| ARS vs | Weighted tardiness | Changed operations | Changes within the current shift |
|---|---|---|---|
| Full rescheduling | +2.7% (not significant) | **−47%** | **−28%** |
| Two-stage (fewest late, then fewest changes) | 0% (not significant) | **−41%** | −11% (not significant) |
| Classic match-up | 0% (not significant) | **−11%** | **−20%** |
| Weighted stability (λ = 1) | **−6.7%** | **−23%** | +50% (more, significant) |
| Right shift | **−37%** | — | — |

Percentages: the relative change in each of the 90 pairs, median (pairs where the other method made zero changes are left out). Bold: Wilcoxon signed-rank test p < 0.05 (unadjusted for multiple comparisons); "not significant" means no significant difference was observed, not that the methods are proven equal.

![Test results](docs/img/mk_results_en.png)

- In short: tardiness comparable to full rescheduling (no significant difference), with almost half as many changes on the floor and 28% fewer changes in the current shift.
- Weighted stability with λ = 1 protects the current shift best but has more tardiness; ARS has less tardiness and fewer changes overall, at the cost of more changes in the current shift.
- Right shift changes nothing, but its weighted tardiness is higher (ARS is 37% lower).
- On the largest instance, MK10 (240 operations, 15 machines), ARS has both less tardiness (median −11%, better in 11 of 15 scenarios, p = 0.015) and fewer changes (−43%) than full rescheduling. A likely reason is that the full model is too big to solve well in 1 s. MK09 has the same 240 operations and does not show this, so it is not a general "bigger is better" result.
- Unit tests check every plan that 5 of the methods publish on MK01 and the packaging plant: machine eligibility, processing times, job order and transport time, no overlap including setups, and no work during known downtime.

### Larger instances (2 s per repair)

Packaging plant, MK13–15 and the 100-order case, 50 pairs:

| ARS vs | Weighted tardiness | Changed operations | Changes within the current shift |
|---|---|---|---|
| Full rescheduling | 0% (not significant) | **−58%** | **−46%** |
| Two-stage | −0.1% (not significant) | **−49%** | −9.5% (not significant) |
| Classic match-up | +3.0% (more, significant) | **−25%** | **−42%** |
| Weighted stability (λ = 1) | **−5.3%** | **−45%** | −8.4% (not significant) |
| Right shift | **−46%** | — | — |

Percentages and bold are computed as in the table above.

- Packaging plant (10 scenarios): on average 58% fewer changes than full rescheduling and 8% more weighted tardiness; neither is significant.
- The unfavourable results are listed too: on MK13 full rescheduling has clearly lower tardiness (ARS median +43%, p = 0.027). On the 100-order case no solver-based method improves much on right shift within 2 s; every method ends with about 37 late orders.

### LightGBM repair selector

A separate run on the same 90 test scenarios compares the selector with the other methods:

| Selector vs | Weighted tardiness | Changed operations | Changes within the current shift |
|---|---|---|---|
| Rule-based ARS | +2.4% (not significant) | **−11%** | 0% (not significant) |
| Full rescheduling | +3.2% (not significant) | **−54%** | **−18%** |
| Two-stage | +0.6% (not significant) | **−46%** | 0% (not significant) |
| Classic match-up | +0.4% (not significant) | **−24%** | 0% (not significant) |
| Weighted stability (λ = 1) | **−2.7%** | **−37%** | +24% (more, significant) |
| Right shift | **−35%** | — | — |

Percentages and bold are computed as in the table above. Because this is a separate run, rule-based ARS vs full rescheduling comes out at −49% changes and −20% in the current shift here, slightly different from the table above.

**Why the selector saves changes rather than tardiness**: in an offline check (validation events from the training data, λ = 0.5), even picking the best action in hindsight at every breakdown gives only 2% less tardiness than rule-based ARS, but 39% fewer changes. Tardiness seems to depend mostly on how long repairs actually take and on processing noise, which leaves little room for the choice of repair action (`results/models/selector_offline.csv`).

**The scope predictor (per operation) was dropped**: against rule-based ARS it had 2.9% more weighted tardiness (15% more on average) and 24% more changes, both significantly worse. It made 11% fewer changes in the current shift, but overall it did not pay off.

<details>
<summary>Mean of every method (90 runs)</summary>

| Method | Weighted tardiness | Late orders | Changed ops | Changes in current shift | Machine changes | Mean solve time (s) |
|---|---|---|---|---|---|---|
| **ARS** (this project) | 1450 | 11.9 | 71 | 11.4 | 12.5 | 0.7 |
| LightGBM scope predictor (per operation) | 1668 | 12.1 | 96 | 8.3 | 17.8 | 0.6 |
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
- On larger instances ARS does not win everywhere: on MK13 full rescheduling has lower tardiness, and on the 100-order case no method improves on right shift within 2 s. That size needs more solver time or a decomposition.
- Simulation only; not yet used on a real line.

## Reproduce

```powershell
pip install -r requirements.txt
python -m pytest -q tests                     # unit tests
python experiments/run_eval.py mk             # main test (90 runs)
python experiments/run_eval.py final          # LightGBM repair selector (90 runs)
python experiments/run_eval.py scale          # larger instances (50 runs, 2 s)
python experiments/analyze.py results/eval_mk.csv --target ars_rule
python experiments/plot_readme.py results/eval_mk.csv docs/img/mk_results_en.png en
```

Both `run_eval.py` runs need trained models first: `mk` uses the per-operation model (`make_labels.py` → `train_models.py`) and `final` uses the per-event selector (`make_event_data.py` → `train_selector.py`); usage is at the top of each script.

Each CP-SAT repair has a 1 s time limit (2 s on the larger instances, 4 threads by default), so numbers vary slightly with machine speed. The results here were run on Windows 11, Python 3.13, an Intel i7-13620H and 16 GB RAM.

Main code: `src/smartreschedule/solver.py` (CP-SAT model), `policies.py` (ARS and baselines), `features.py` (scope rules and features), `selector.py` (LightGBM repair selector), `sim.py` (shop-floor execution), `episode.py` (one full run of breakdowns, repairs and execution), `instance.py` (instances and due dates), `packaging.py` (packaging plant data), `app/` (web app).

## Data sources

- Brandimarte, P. (1993). Routing and scheduling in a flexible job shop by tabu search. *Annals of Operations Research*, 41, 157–183.
- Tarigan, M. (2025). *Data for Flexible Packaging Scheduling*. Mendeley Data, DOI 10.17632/h66hb89k6z.1, CC BY 4.0
