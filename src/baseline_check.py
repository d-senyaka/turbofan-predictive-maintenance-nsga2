import sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pm_core import Sim, plan_none, plan_rule, plan_hungarian, hill_climb, repair, job_hours, H, N_CREWS

out = sys.argv[1]
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
rows = []
for sd in [1, 2, 3, 4, 5]:
    d = np.load(f"{out}/fleet{sd}_scenarios.npz")
    scale = float(d["scale"])
    hours = job_hours(d["weeks"], scale)
    sim = Sim(d["weeks"], hours)
    # backtest world: ONE scenario = the real remaining life of each engine (same cap as the model, for consistency)
    true = Sim(np.minimum(d["true_rul_cycles"] / scale, 125 / scale)[None, :], hours)
    rng = np.random.default_rng(sd)
    plans = {}
    plans["B0 no planned maintenance"] = plan_none(sim)
    plans["B1 rule: median-1wk"] = plan_rule(sim, 50)
    plans["B2 rule: q20-1wk"] = plan_rule(sim, 20)
    wh, ch = plan_hungarian(sim)
    plans["B3 exact assignment (no queue)"] = (wh, ch)
    t0 = time.time()
    plans["B4 hill-climb from B3 (full sim)"] = hill_climb(sim, wh, ch, ITERS, rng)
    dt = time.time() - t0
    for name, (w, c) in plans.items():
        w, c = repair(w, sim.hours)
        r = sim.evaluate(w, c)
        b = true.evaluate(w, c, use_pen=False)
        rows.append(dict(fleet=sd, method=name, f1=r["f1"], f2=r["f2"], f1_plus_f2=r["f1"] + r["f2"], f3_peak_h=r["f3"], crew_gap_h=r["crew_gap"],
                         exp_fail=r["fail"], exp_down_wk=r["down"], planned=r["planned"],
                         real_fail=b["fail"], real_down_wk=b["down"], real_cost=b["money"]))
    print(f"fleet {sd}: hill-climb {ITERS} iters took {dt:.1f}s ({dt / ITERS * 1000:.2f} ms/eval incl. repair)")

df = pd.DataFrame(rows)
pd.set_option("display.width", 220)
g = df.drop(columns="fleet").groupby("method", sort=False).mean().round(1)
print("\nMean over 5 fleets. f1/f2 = model's expected costs over 200 scenarios; real_* = replay on TRUE remaining life")
print(g.to_string())
print("\nPer-fleet f1+f2 (model) :")
print(df.pivot(index="method", columns="fleet", values="f1_plus_f2").loc[g.index].round(0).to_string())
print("\nPer-fleet real_cost (backtest):")
print(df.pivot(index="method", columns="fleet", values="real_cost").loc[g.index].round(0).to_string())
df.to_csv(f"{out}/baseline_check.csv", index=False)
