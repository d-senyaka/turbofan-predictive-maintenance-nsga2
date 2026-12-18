import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2])
from pm_core import Sim, job_hours, plan_rule, plan_hungarian, hill_climb
from nsga2 import Problem, hypervolume
from pm_pymoo import run_pymoo_nsga2, MaintenanceProblem
out = sys.argv[1]; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
rows = []
for sd in range(1, 6):
    d = np.load(f"{out}/fleet{sd}_scenarios.npz"); sim = Sim(d["weeks"], job_hours(d["weeks"], float(d["scale"]))); prob = Problem(sim)
    b = {k: np.array(prob.objectives(w)) for k, w in {"B1": plan_rule(sim, 50)[0], "B2": plan_rule(sim, 20)[0], "B3": plan_hungarian(sim)[0]}.items()}
    ref = 1.05 * np.max(list(b.values()), axis=0)
    for s in range(seeds):
        t = time.time(); X, F, ne = run_pymoo_nsga2(sim, seed=s); dt = time.time() - t
        assert all(np.bincount(w[w > 0], minlength=13).max() <= 3 for w in X)
        rows.append(dict(fleet=sd, seed=s, evals=ne, front=len(F), min_f12=(F[:, 0] + F[:, 1]).min(), B3=b["B3"][:2].sum(),
                         hv3=hypervolume(F, ref) / np.prod(ref), dom_B3=float(((F <= b["B3"] + 1e-9).all(1) & (F < b["B3"] - 1e-9).any(1)).any()), secs=dt))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{out}/pymoo_check.csv", index=False)
print(df.groupby("fleet")[["min_f12", "B3", "front", "hv3", "dom_B3", "secs"]].mean().round(3)); print("mean min_f12 %.1f  hv3 %.4f dom_B3 %.2f evals %d" % (df.min_f12.mean(), df.hv3.mean(), df.dom_B3.mean(), df.evals.iloc[0]))
