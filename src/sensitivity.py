import sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_rule, plan_hungarian, hill_climb, PARAMS
from nsga2 import Problem, nsga2
out = sys.argv[1]
POP, GENS, PC, LAM = 200, 99, 0.6, 1.0

def job(a):
    sd, key, mult, seed = a
    d = np.load(f"{out}/fleet{sd}_scenarios.npz"); hrs = job_hours(d["weeks"], float(d["scale"]))
    prm = {} if key == "base" else {key: PARAMS[key] * mult}
    sim = Sim(d["weeks"], hrs, prm); prob = Problem(sim)
    wh = plan_hungarian(sim)[0]; b3 = sum(prob.objectives(wh)[:2])
    r = nsga2(prob, POP, GENS, PC, LAM, seed)
    hc = hill_climb(sim, wh, None, POP * (GENS + 1), np.random.default_rng(seed))[0]
    return dict(fleet=sd, param=key, mult=mult, seed=seed, B3=b3, nsga2=float((r["F"][:, 0] + r["F"][:, 1]).min()),
                hc20k=sum(prob.objectives(hc)[:2]), nsga2_dom_B3=float(((r["F"] <= np.array(prob.objectives(wh)) + 1e-9).all(1)).any()))

if __name__ == "__main__":
    cases = [("base", 1.0)] + [(k, m) for k in ("C_f", "c_dt", "C_s", "v") for m in (0.5, 1.5)]
    jobs = [(sd, k, m, s) for sd in range(1, 6) for k, m in cases for s in range(2)]
    with Pool(2) as p: res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame(res); df.to_csv(f"{out}/sensitivity.csv", index=False)
    g = df.groupby(["param", "mult"])[["B3", "nsga2", "hc20k", "nsga2_dom_B3"]].mean()
    g["nsga2_vs_B3_%"] = 100 * (g.nsga2 / g.B3 - 1); g["hc_vs_B3_%"] = 100 * (g.hc20k / g.B3 - 1)
    print(g.round(2).to_string()); print("done")
