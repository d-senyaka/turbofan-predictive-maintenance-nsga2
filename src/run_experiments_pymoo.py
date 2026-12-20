"""Main experiments with the FINAL optimiser (pymoo NSGA-II). Usage: python run_experiments_pymoo.py outputs src POP LAM PC
Same metrics as run_experiments.py (which holds the from-scratch ablations). 5 fleets x 10 seeds, 20,000 evaluations each."""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import plan_rule, plan_hungarian, hill_climb
from nsga2 import Problem
from pm_pymoo import run_pymoo_nsga2
from run_experiments import setup, summarise
out = sys.argv[1]; POP, LAM, PC = int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
GENS = int(round(20000 / POP)) - 1

def job(a):
    sd, seed = a
    sim, true = setup(sd); prob = Problem(sim); base = {}
    plans = {"B1": plan_rule(sim, 50)[0], "B2": plan_rule(sim, 20)[0], "B3": plan_hungarian(sim)[0]}
    for k, w in plans.items(): base[k] = np.array(prob.objectives(w))
    w4 = hill_climb(sim, plans["B3"], None, 4000, np.random.default_rng(sd))[0]; base["B4"] = np.array(prob.objectives(w4))
    ref = 1.05 * np.max([base["B1"], base["B2"], base["B3"]], axis=0)
    t0 = time.time()
    X, F, ne = run_pymoo_nsga2(sim, pop=POP, gens=GENS, pc=PC, lam=LAM, seed=seed)
    row = summarise(sd, "pymoo_nsga2", seed, F, X, ref, sim, true, base)
    row.update(secs=time.time() - t0, evals=ne, B3_f12=base["B3"][0] + base["B3"][1], B4_f12=base["B4"][0] + base["B4"][1],
               real_B3=true.evaluate(plans["B3"], use_pen=False)["money"], real_B4=true.evaluate(w4, use_pen=False)["money"])
    return row

if __name__ == "__main__":
    t0 = time.time()
    with Pool(2) as p: rows = p.map(job, [(sd, s) for sd in range(1, 6) for s in range(10)], chunksize=1)
    df = pd.DataFrame(rows); df.to_csv(f"{out}/experiments_pymoo.csv", index=False)
    print(f"pymoo NSGA-II (pop {POP}, lambda {LAM}, pc {PC}); 50 runs; {time.time() - t0:.0f}s")
    print(df.groupby("fleet")[["min_f12", "B3_f12", "B4_f12", "hv3", "front", "real_cheap", "real_B3", "real_B4"]].mean().round(3).to_string())
    m = df[["min_f12", "B3_f12", "B4_f12", "hv3", "front", "secs", "real_cheap", "real_comp", "real_B3", "real_B4",
            "beats_B3_f12", "beats_B4_f12", "dom_B3", "dom_B4"]].mean().round(4)
    print("\nOVERALL MEANS\n" + m.to_string())
