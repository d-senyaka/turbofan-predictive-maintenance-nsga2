# Predictive Maintenance Scheduling of a Turbofan Fleet with NSGA-II

Coursework project for **CM4607 Computational Intelligence (Part A)**.

A fleet operator must decide when to service each of 50 turbofan engines over a 12-week horizon with only three repair crews (one job per crew per week). Service too late and engines fail in operation; service too early and remaining life is wasted. This project predicts remaining useful life with machine learning, turns the predictions into simulated failure futures, and uses a multi-objective genetic algorithm (NSGA-II, built on [pymoo](https://pymoo.org)) to search for maintenance schedules.

Data: NASA C-MAPSS **FD001** (simulated run-to-failure turbofan sensor data).

## How it works

| Module | Role | File |
|---|---|---|
| M1 | Sensor selection and 43 features per engine (rolling means over 10 and 30 cycles) | `src/rul_model.py` |
| M2 | LightGBM quantile models: 7 calibrated remaining-life quantiles per engine (5% to 95%) | `src/rul_model.py` |
| M3 | 200 failure-time scenarios per fleet, sampled from the quantiles | `src/scenarios.py` |
| M4 | NSGA-II on pymoo: custom sampling, mutation and repair operators | `src/pm_pymoo.py` |
| M5 | Schedule simulator (repair queue) giving the three objectives; baselines | `src/pm_core.py` |
| M6 | Decision and validation: trade-off menu, crew roster, baseline comparison, replay on true remaining life | `src/run_demo.py` |

**Chromosome:** 50 integer genes, one per engine. Gene `w_i` in `{0, 1, ..., 12}` is the week engine *i* is serviced (0 = not serviced). Crews are assigned afterwards (heaviest job to the least-loaded crew). A repair step keeps at most 3 jobs per week.

**Objectives (all minimised):**
- `f1` expected failure cost (failures, downtime, and a soft penalty on engines with more than 10% chance of failing before service)
- `f2` expected maintenance cost (planned jobs plus remaining life thrown away by servicing early)
- `f3` peak weekly workload in hours

All costs are assumptions, not data.

## Quick start

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
```

Run the unit tests (15 tests):

```bash
python src/test_core.py
```

Run the demo for fleet 1 (about 20 seconds):

```bash
python src/run_demo.py --fleet 1 --outputs outputs
```

Cap the busiest week at 48 hours:

```bash
python src/run_demo.py --fleet 1 --outputs outputs --peak-cap 48
```

By default the demo loads the saved remaining-life scenarios from `outputs/` and runs the optimiser, simulator and decision modules. To retrain the remaining-life model and regenerate the scenarios first, put the NASA files (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`) in `data/` and add `--full --raw data`. The data is available from the [NASA Prognostics Data Repository](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

The demo prints the trade-off menu (cheapest schedule for each cap on the busiest week), a comparison with the baselines, the crew roster and a risk check. It writes `demo_schedule_fleet1.csv`, `demo_comparison_fleet1.csv` and `demo_pareto_fleet1.png` to `outputs/`.

## Reproducing the experiments

These are slower and regenerate the report tables:

```bash
python src/run_experiments_pymoo.py outputs src 200 1 0.6   # main experiment
python src/tune_pymoo.py outputs src                         # parameter study
python src/cost_transfer.py outputs src                      # schedules under wrong costs
python src/replay_study.py outputs src                       # replay on 30 extra fleets
```

## Repository layout

```
src/        code (12 Python files)
outputs/    saved scenarios, engine lists, experiment results and demo outputs
data/       NASA C-MAPSS FD001 files (only needed with --full)
requirements.txt
```

## Main results (fleet means, assumed costs)

- Planned maintenance roughly halves cost (no maintenance 3,439, best method 1,570).
- NSGA-II beat the exact assignment baseline (Hungarian algorithm) in every run, by 1.2% to 5.5%.
- Schedules planned under wrong costs stayed within 0.9% of the best known on average.
- A plain hill-climb on the same simulator reaches the same lowest cost. The case for NSGA-II here is the set of about 200 trade-off schedules it returns (about six times the hypervolume), not a lower lowest cost.
- Remaining-life model on the 100 test engines: RMSE 16.7 cycles, MAE 12.2, NASA score 518; the 5%-95% interval contains the true value for 89% of engines.

## Limitations

- Costs, horizon, crew count and job hours are assumptions.
- The simulator is simplified (full repair, identical crews, remaining life capped at 125 cycles).
- Validation is thin: replays use the same 100 test engines.
- The risk limit is soft; the demo's optional `--max-risk` filter works only on the returned set and should not be combined with `--peak-cap`.

## Author

Deshan Dineth Senanayake
