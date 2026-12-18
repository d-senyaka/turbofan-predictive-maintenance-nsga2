import sys, time, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_none, plan_rule, plan_hungarian, hill_climb, repair
from nsga2 import Problem, nsga2, random_search, hypervolume, pareto_front
out = sys.argv[1]
POP, GENS, PC, LAM = 200, 99, 0.6, 1.0          # tuned settings, 20,000 evaluations
BUDGET = POP + GENS * POP

def setup(sd):
    d = np.load(f"{out}/fleet{sd}_scenarios.npz"); sc = float(d["scale"]); hrs = job_hours(d["weeks"], sc)
    sim = Sim(d["weeks"], hrs)
    true = Sim(np.minimum(d["true_rul_cycles"] / sc, 125 / sc)[None, :], hrs)
    return sim, true

def summarise(sd, method, seed, F, W, ref, sim, true, base):
    f12 = F[:, 0] + F[:, 1]
    i_cheap = int(np.argmin(f12))
    Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-9)
    i_comp = int(np.argmin(np.linalg.norm(Fn, axis=1)))
    row = dict(fleet=sd, method=method, seed=seed, front=len(F), min_f12=f12.min(),
               hv3=hypervolume(F, ref) / np.prod(ref), hv2=hypervolume(F[:, :2], ref[:2]) / np.prod(ref[:2]),
               cheap_f3=F[i_cheap, 2], comp_f12=f12[i_comp], comp_f3=F[i_comp, 2])
    for k in ("B3", "B4"):
        b = base[k]
        row[f"beats_{k}_f12"] = float(f12.min() < b[0] + b[1] - 1e-9)
        row[f"dom_{k}"] = float(((F <= b + 1e-9).all(1) & (F < b - 1e-9).any(1)).any())     # a front member dominates the baseline on all 3 objectives
    row["real_cheap"] = true.evaluate(W[i_cheap], use_pen=False)["money"]
    row["real_comp"] = true.evaluate(W[i_comp], use_pen=False)["money"]
    return row

def job(a):
    sd, method, seed = a
    sim, true = setup(sd); prob = Problem(sim)
    base = {}
    plans = {"B1": plan_rule(sim, 50)[0], "B2": plan_rule(sim, 20)[0], "B3": plan_hungarian(sim)[0]}
    for k, w in plans.items(): base[k] = np.array(prob.objectives(w))
    rng0 = np.random.default_rng(sd)
    w4 = hill_climb(sim, plans["B3"], None, 4000, rng0)[0]; base["B4"] = np.array(prob.objectives(w4))
    ref = 1.05 * np.max([base["B1"], base["B2"], base["B3"]], axis=0)
    t0 = time.time(); hist = None
    if method == "nsga2_informed":  r = nsga2(prob, POP, GENS, PC, LAM, seed, "informed", True)
    elif method == "nsga2_uniform": r = nsga2(prob, POP, GENS, PC, LAM, seed, "uniform", False)
    elif method == "random_search": r = random_search(prob, BUDGET, seed)
    elif method == "hillclimb_20k":
        w = hill_climb(sim, plans["B3"], None, BUDGET, np.random.default_rng(100 + seed))[0]
        r = dict(F=np.array([prob.objectives(w)]), W=np.array([w]), hist=np.array([]))
    row = summarise(sd, method, seed, r["F"], r["W"], ref, sim, true, base)
    row["secs"] = time.time() - t0
    row["B3_f12"] = base["B3"][0] + base["B3"][1]; row["B4_f12"] = base["B4"][0] + base["B4"][1]
    row["real_B3"] = true.evaluate(plans["B3"], use_pen=False)["money"]; row["real_B4"] = true.evaluate(w4, use_pen=False)["money"]
    return row, r["F"], r["hist"], base, ref

if __name__ == "__main__":
    jobs = [(sd, "nsga2_informed", s) for sd in range(1, 6) for s in range(10)]
    jobs += [(sd, "nsga2_uniform", s) for sd in range(1, 6) for s in range(5)]
    jobs += [(sd, "random_search", s) for sd in range(1, 6) for s in range(5)]
    jobs += [(sd, "hillclimb_20k", s) for sd in range(1, 6) for s in range(5)]
    t0 = time.time()
    with Pool(2) as p: res = p.map(job, jobs, chunksize=1)
    pickle.dump([(j, r[1], r[2], r[3], r[4]) for j, r in zip(jobs, res)], open(f"{out}/experiments.pkl", "wb"))
    df = pd.DataFrame([r[0] for r in res]); df.to_csv(f"{out}/experiments.csv", index=False)
    print("done in %.0fs" % (time.time() - t0))
