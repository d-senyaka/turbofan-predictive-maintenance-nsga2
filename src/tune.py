import sys, itertools, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_rule, plan_hungarian
from nsga2 import Problem, nsga2, hypervolume
out = sys.argv[1]

def load(sd):
    d = np.load(f"{out}/fleet{sd}_scenarios.npz")
    return Problem(Sim(d["weeks"], job_hours(d["weeks"], float(d["scale"]))))

def ref_for(prob):
    Fs = [prob.objectives(w) for w, _ in (plan_rule(prob.sim, 50), plan_rule(prob.sim, 20), plan_hungarian(prob.sim))]
    return 1.05 * np.max(Fs, axis=0)

def job(a):
    sd, pop, lam, pc, seed = a
    prob = load(sd); ref = ref_for(prob)
    gens = int(round(10000 / pop)) - 1
    r = nsga2(prob, pop=pop, gens=gens, pc=pc, lam=lam, seed=seed)
    return a, hypervolume(r["F"], ref) / np.prod(ref), float((r["F"][:, 0] + r["F"][:, 1]).min())

if __name__ == "__main__":
    grid = list(itertools.product([1, 2], [50, 100, 200], [1, 2, 4], [0.6, 0.9], [0, 1]))
    t0 = time.time()
    with Pool(2) as p:
        res = p.map(job, grid)
    import pandas as pd
    df = pd.DataFrame([dict(fleet=a[0], pop=a[1], lam=a[2], pc=a[3], seed=a[4], hv=h, best=b) for a, h, b in res])
    df.to_csv(f"{out}/tuning.csv", index=False)
    g = df.groupby(["pop", "lam", "pc"])[["hv", "best"]].mean().sort_values("hv", ascending=False)
    print(g.round(4).to_string()); print("took %.0fs" % (time.time() - t0))
