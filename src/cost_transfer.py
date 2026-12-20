"""Do plans made with the WRONG cost assumptions still hold up?
For each fleet, a schedule is planned under the base costs, then scored under each altered cost setting (each cost x0.5 and x1.5).
We compare its regret with the regret of the exact solver B3 planned under the same wrong (base) costs.
Regret = (cost of the plan under the true costs) / (cost of the best plan found when planning with the true costs) - 1.
The 'best plan under the true costs' is the best of: B3 re-solved, hill-climb, and NSGA-II (pymoo), all re-run under those costs."""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_hungarian, hill_climb, PARAMS
from pm_pymoo import run_pymoo_nsga2
out = sys.argv[1]
CASES = [(k, m) for k in ("C_f", "c_dt", "C_s", "v") for m in (0.5, 1.5)]

def cost(sim, w):
    r = sim.evaluate(w)
    return r["f1"] + r["f2"]

def job(sd):
    d = np.load(f"{out}/fleet{sd}_scenarios.npz"); hrs = job_hours(d["weeks"], float(d["scale"]))
    base = Sim(d["weeks"], hrs)
    X, F, _ = run_pymoo_nsga2(base, pop=200, gens=100, pc=0.6, lam=1.0, seed=0)
    w_ga = X[np.argmin(F[:, 0] + F[:, 1])]; w_b3 = plan_hungarian(base)[0]
    rows = []
    for k, m in CASES:
        sim = Sim(d["weeks"], hrs, {k: PARAMS[k] * m})
        X2, F2, _ = run_pymoo_nsga2(sim, pop=200, gens=100, pc=0.6, lam=1.0, seed=1)
        ref = min(cost(sim, plan_hungarian(sim)[0]), (F2[:, 0] + F2[:, 1]).min(), cost(sim, hill_climb(sim, plan_hungarian(sim)[0], None, 4000, np.random.default_rng(sd))[0]))
        rows.append(dict(fleet=sd, param=k, mult=m, best_known=ref, ga_base_plan=cost(sim, w_ga), b3_base_plan=cost(sim, w_b3), b3_replanned=cost(sim, plan_hungarian(sim)[0])))
    return rows

if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, range(1, 6))
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(f"{out}/cost_transfer.csv", index=False)
    for c in ("ga_base_plan", "b3_base_plan", "b3_replanned"):
        df["regret_" + c] = 100 * (df[c] / df.best_known - 1)
    g = df.groupby(["param", "mult"])[["regret_ga_base_plan", "regret_b3_base_plan", "regret_b3_replanned"]].mean().round(2)
    print("Mean regret (%) over 5 fleets; plan made with base costs, scored under the altered costs:"); print(g.to_string())
    print("\nOverall mean regret %:", df[["regret_ga_base_plan", "regret_b3_base_plan", "regret_b3_replanned"]].mean().round(2).to_dict())
    print("Worst case %:", df[["regret_ga_base_plan", "regret_b3_base_plan", "regret_b3_replanned"]].max().round(2).to_dict())
