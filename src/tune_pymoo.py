"""Parameter tuning of the pymoo NSGA-II on ALL 5 fleets (18 settings x 5 fleets x 2 seeds), ~10,000 evaluations each.
Score = hypervolume of the Pareto set, normalised by the reference box (reference = 1.05 x the worst of B1, B2, B3)."""
import sys, itertools, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_rule, plan_hungarian
from nsga2 import Problem, hypervolume
from pm_pymoo import run_pymoo_nsga2
out = sys.argv[1]

def job(a):
    sd, pop, lam, pc, seed = a
    d = np.load(f"{out}/fleet{sd}_scenarios.npz")
    sim = Sim(d["weeks"], job_hours(d["weeks"], float(d["scale"]))); prob = Problem(sim)
    ref = 1.05 * np.max([prob.objectives(w) for w in (plan_rule(sim, 50)[0], plan_rule(sim, 20)[0], plan_hungarian(sim)[0])], axis=0)
    X, F, ne = run_pymoo_nsga2(sim, pop=pop, gens=int(round(10000 / pop)), pc=pc, lam=lam, seed=seed)
    return dict(fleet=sd, pop=pop, lam=lam, pc=pc, seed=seed, hv=hypervolume(F, ref) / np.prod(ref), best=float((F[:, 0] + F[:, 1]).min()))

if __name__ == "__main__":
    grid = list(itertools.product(range(1, 6), [50, 100, 200], [1, 2, 4], [0.6, 0.9], [0, 1]))
    t0 = time.time()
    with Pool(2) as p:
        rows = p.map(job, grid, chunksize=1)
    df = pd.DataFrame(rows); df.to_csv(f"{out}/tuning_pymoo.csv", index=False)
    # normalise hv within each fleet (fleets differ a lot in scale), then average over fleets and seeds
    df["hv_rel"] = df.hv / df.groupby("fleet").hv.transform("max")
    g = df.groupby(["pop", "lam", "pc"]).agg(hv_rel=("hv_rel", "mean"), hv_rel_sd=("hv_rel", "std"), best=("best", "mean")).sort_values("hv_rel", ascending=False)
    print(g.round(3).to_string()); print("took %.0fs" % (time.time() - t0))
