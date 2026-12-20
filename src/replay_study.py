"""More than 5 'real worlds': 30 additional random fleets of 50 engines drawn from the 100 FD001 test engines.
For each fleet we build the 200 scenarios from the model's calibrated quantiles (as in scenarios.py), plan with B3, B4 and NSGA-II (pymoo,
cheapest schedule), and replay every plan on the engines' TRUE remaining life (capped at 125 like the model). Cost units are assumed."""
import sys, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_rule, plan_hungarian, hill_climb, H
from pm_pymoo import run_pymoo_nsga2
out = sys.argv[1]
df = pd.read_csv(f"{out}/fd001_test_rul_quantiles_calibrated.csv"); summ = json.load(open(f"{out}/fd001_rul_model_summary.json"))
CAP, QS, SCALE = summ["cap"], np.array(summ["qs"]), 6.0
Q = df[[f"q{int(q * 100):02d}" for q in QS]].values; true_rul = df.true_rul.values

def sample_cycles(q_row, u):                      # identical to scenarios.py
    lo = q_row[0] - (q_row[1] - q_row[0]); hi = q_row[-1] + (q_row[-1] - q_row[-2])
    kv = np.maximum.accumulate(np.clip(np.concatenate([[lo], q_row, [hi]]), 1, CAP))
    return np.interp(u, np.concatenate([[0.0], QS, [1.0]]), kv)

def job(sd):
    ix = np.random.default_rng(sd).choice(100, size=50, replace=False)
    U = np.random.default_rng(1000 + sd).uniform(0, 1, size=(200, 50))
    weeks = np.column_stack([sample_cycles(Q[ix[j]], U[:, j]) for j in range(50)]) / SCALE
    hrs = job_hours(weeks, SCALE); sim = Sim(weeks, hrs)
    true = Sim(np.minimum(true_rul[ix] / SCALE, CAP / SCALE)[None, :], hrs)
    w3 = plan_hungarian(sim)[0]
    plans = {"B1": plan_rule(sim, 50)[0], "B2": plan_rule(sim, 20)[0], "B3": w3, "B4": hill_climb(sim, w3, None, 4000, np.random.default_rng(sd))[0]}
    X, F, _ = run_pymoo_nsga2(sim, pop=200, gens=50, pc=0.6, lam=1.0, seed=sd)
    plans["NSGA2"] = X[np.argmin(F[:, 0] + F[:, 1])]
    row = dict(fleet=sd)
    for k, w in plans.items():
        row["real_" + k] = true.evaluate(w, use_pen=False)["money"]; row["model_" + k] = sim.evaluate(w)["f1"] + sim.evaluate(w)["f2"]
    return row

if __name__ == "__main__":
    with Pool(2) as p:
        rows = p.map(job, range(101, 131))
    r = pd.DataFrame(rows); r.to_csv(f"{out}/replay_study.csv", index=False)
    rng = np.random.default_rng(0)
    print("30 extra fleets. Mean cost replayed on the TRUE remaining life (lower is better):")
    print(r[[c for c in r if c.startswith("real_")]].mean().round(1).to_string())
    print("\nExpected cost in the model:"); print(r[[c for c in r if c.startswith("model_")]].mean().round(1).to_string())
    for a, b in [("NSGA2", "B3"), ("NSGA2", "B4"), ("B4", "B3")]:
        dlt = (r["real_" + a] - r["real_" + b]).values
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(5000)]
        print(f"{a} minus {b} (replay): mean {dlt.mean():+.1f}, 95% bootstrap CI [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}], {a} cheaper in {np.mean(dlt < 0) * 100:.0f}% of fleets")
