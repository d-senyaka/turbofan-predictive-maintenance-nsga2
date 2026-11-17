# Stochastic Predictive Maintenance Scheduling for Turbofan Fleets (ML + NSGA-II)

An end-to-end **Predict-Then-Optimize** framework for airline fleet maintenance scheduling under degradation uncertainty, developed for **CM4607 Computational Intelligence**.

## System Architecture
1. **Telemetry & Feature Engineering (`src/preprocessing.py`):** Processes NASA C-MAPSS (`FD001`) multi-sensor flight cycle trajectories, removes zero-variance sensors, and extracts rolling degradation features.
2. **Probabilistic RUL & Scenario Generator (`src/rul_predictor.py`):** Predicts per-engine Remaining Useful Life (RUL) distributions and generates $S = 50$ Monte Carlo failure-week trajectories to capture prognostic uncertainty.
3. **Multi-Objective Evolutionary Scheduler (`src/nsga2_scheduler.py`):** Uses **NSGA-II** with a paired integer chromosome `[(week_i, crew_i)]` and a feasibility-preserving repair operator to optimize across all simulated scenarios simultaneously:
   - **$f_1$:** Expected unplanned failure & Aircraft-on-Ground (AOG) downtime cost
   - **$f_2$:** Preventive maintenance & premature component replacement waste cost
   - **$f_3$:** Maintenance crew workload imbalance ($\sigma$ of assigned labor hours)

## Quickstart
```bash
# 1. Create & activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows PowerShell: .\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Layer 1 standalone scheduler test
python experiments/layer1_ga_dummy.py
