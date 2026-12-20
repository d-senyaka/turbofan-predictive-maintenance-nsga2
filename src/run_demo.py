"""One-command demo of the whole solution.

    python src\\run_demo.py --fleet 1                      # uses the saved ML scenarios in outputs/
    python src\\run_demo.py --fleet 1 --peak-cap 48        # pick the cheapest schedule whose busiest week is <= 48 hours
    python src\\run_demo.py --fleet 1 --full --raw data    # also re-runs the ML stage and scenario generation first

Pipeline: M1-M2 ML RUL model -> M3 200 failure scenarios -> M4 NSGA-II (pymoo) searching schedules ->
M5 simulator scoring every schedule -> M6 decision: a schedule, a crew roster, a comparison with the baselines,
and a replay on the engines' TRUE remaining life.
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pm_core import Sim, job_hours, plan_none, plan_rule, plan_hungarian, hill_climb, assign_crews, H, N_CREWS
from nsga2 import hypervolume
from pm_pymoo import run_pymoo_nsga2

ap = argparse.ArgumentParser()
ap.add_argument("--fleet", type=int, default=1, choices=[1, 2, 3, 4, 5])
ap.add_argument("--outputs", default="outputs")
ap.add_argument("--raw", default="data", help="folder with the NASA C-MAPSS files (only used with --full)")
ap.add_argument("--full", action="store_true", help="re-run the ML model and scenario generation first")
ap.add_argument("--peak-cap", type=float, default=None, help="max planned hours allowed in any week (default: no cap, cheapest schedule)")
ap.add_argument("--max-risk", type=float, default=None, help="reject schedules in which any serviced engine has more than this chance (0-1) of failing before its service week")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gens", type=int, default=100)
a = ap.parse_args()
out = a.outputs
os.makedirs(out, exist_ok=True)

if a.full or not os.path.exists(f"{out}/fleet{a.fleet}_scenarios.npz"):
    print("[M1-M3] running the ML model and the scenario generator ...")
    subprocess.run([sys.executable, os.path.join(HERE, "rul_model.py"), a.raw, out], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "scenarios.py"), out, "6"], check=True)

d = np.load(f"{out}/fleet{a.fleet}_scenarios.npz")
scale = float(d["scale"])
hours = job_hours(d["weeks"], scale)
sim = Sim(d["weeks"], hours)
true = Sim(np.minimum(d["true_rul_cycles"] / scale, 125 / scale)[None, :], hours)     # one 'scenario' = the real remaining life
units = pd.read_csv(f"{out}/fleet{a.fleet}_engines.csv").engine_unit.values
print(f"[M1-M3] fleet {a.fleet}: 50 engines, {sim.S} failure scenarios each, {scale:g} cycles = 1 week, {H}-week horizon, {N_CREWS} crews")

# ---- baselines
B = {"B0 no planned maintenance": plan_none(sim)[0], "B1 rule: median-1wk": plan_rule(sim, 50)[0], "B2 rule: q20-1wk": plan_rule(sim, 20)[0]}
wh = plan_hungarian(sim)[0]
B["B3 exact assignment (no queue)"] = wh
B["B4 hill-climb from B3 (4000 steps)"] = hill_climb(sim, wh, None, 4000, np.random.default_rng(a.fleet))[0]

# ---- M4 + M5: NSGA-II on pymoo
print(f"[M4-M5] NSGA-II (pymoo), population 200, {a.gens} generations ...")
X, F, nev = run_pymoo_nsga2(sim, pop=200, gens=a.gens, pc=0.6, lam=1.0, seed=a.seed)
print(f"        {nev} schedules evaluated, Pareto set of {len(F)} schedules")

# ---- M6: decision
cap = a.peak_cap if a.peak_cap is not None else np.inf
weff = np.where(X > 0, X, H + 1)
risk = (sim.F[None, :, :] < weff[:, None, :]).mean(1)             # (schedules, engines): chance of failing before the planned service
max_risk = np.where(X > 0, risk, 0.0).max(1)                       # worst risk among the engines that are serviced
ok = np.flatnonzero((F[:, 2] <= cap + 1e-9) & (max_risk <= (a.max_risk if a.max_risk is not None else np.inf) + 1e-9))
if len(ok) == 0:
    sys.exit("No schedule in the Pareto set satisfies the peak-hours cap and the risk limit together. Relax one of them.")
best = ok[np.argmin(F[ok, 0] + F[ok, 1])]
w = X[best]
crew = assign_crews(w, hours)

print("\n[M6] Trade-off menu (cheapest schedule for each cap on the busiest week):")
menu = []
for c in [72, 56, 48, 40, 32, 24]:
    k = np.flatnonzero(F[:, 2] <= c + 1e-9)
    if len(k):
        j = k[np.argmin(F[k, 0] + F[k, 1])]
        menu.append(dict(peak_cap_h=c, f1_failure=F[j, 0], f2_maintenance=F[j, 1], total=F[j, 0] + F[j, 1], busiest_week_h=F[j, 2], jobs=int((X[j] > 0).sum())))
print(pd.DataFrame(menu).round(0).to_string(index=False))

rows = []
for name, wb in B.items():
    r, t = sim.evaluate(wb), true.evaluate(wb, use_pen=False)
    rows.append(dict(method=name, f1_plus_f2=r["f1"] + r["f2"], busiest_week_h=r["f3"], jobs=r["planned"], exp_failures=r["fail"], replay_true_life=t["money"]))
r, t = sim.evaluate(w), true.evaluate(w, use_pen=False)
rows.append(dict(method=("NSGA-II chosen (no cap)" if cap == np.inf else f"NSGA-II chosen (cap {int(cap)} h)"), f1_plus_f2=r["f1"] + r["f2"], busiest_week_h=r["f3"], jobs=r["planned"], exp_failures=r["fail"], replay_true_life=t["money"]))
cmp_ = pd.DataFrame(rows)
print("\n[M6] Chosen schedule against the baselines (cost units are assumed; replay = the engines' real remaining life):")
print(cmp_.round(1).to_string(index=False))

sched = pd.DataFrame({"engine_unit": units, "service_week": w, "crew": np.where(w > 0, crew + 1, 0), "job_hours": np.where(w > 0, hours, 0),
                      "chance_fail_before_service": [float(np.mean(sim.F[:, i] < (w[i] if w[i] > 0 else H + 1))) for i in range(sim.N)]})
sched = sched[sched.service_week > 0].sort_values(["service_week", "crew"])
print(f"\n[M6] Roster: {len(sched)} engines serviced, {sim.N - len(sched)} left alone this horizon")
for wk, g in sched.groupby("service_week"):
    print(f"  week {wk:2d}: " + "; ".join(f"crew {int(c)} -> engine {int(u)} ({int(h)} h)" for u, c, h in zip(g.engine_unit, g.crew, g.job_hours)))

warn_late = [(int(u), round(float(r), 2)) for u, r, ww in zip(units, risk[best], w) if ww > 0 and r > 0.25]
p_fail = (sim.F <= H).mean(0)
warn_skip = [(int(u), round(float(q), 2)) for u, q, ww in zip(units, p_fail, w) if ww == 0 and q > 0.5]
print("\n[M6] Risk check:")
print(f"  worst chance that a serviced engine fails before its service week: {max_risk[best]:.0%}")
print("  serviced engines above 25% risk (engine, chance):", warn_late if warn_late else "none")
print("  engines left alone although they fail within the horizon in over half the scenarios (engine, chance):", warn_skip if warn_skip else "none")
if warn_late:
    print("  -> a tight workload cap pushes some risky engines later. Use --max-risk 0.25 to forbid that.")

tag = f"fleet{a.fleet}"
sched.to_csv(f"{out}/demo_schedule_{tag}.csv", index=False)
cmp_.to_csv(f"{out}/demo_comparison_{tag}.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
sc = ax[0].scatter(F[:, 0], F[:, 1], c=F[:, 2], cmap="viridis_r", s=14)
ax[0].scatter(F[best, 0], F[best, 1], marker="*", s=220, c="red", zorder=5, label="chosen schedule")
for (n, wb), mk in zip(B.items(), ["x", "s", "D", "^", "v"]):
    if "B0" in n:
        continue
    rr = sim.evaluate(wb)
    ax[0].scatter(rr["f1"], rr["f2"], marker=mk, s=60, c="k", label=n.split(" ")[0])
ax[0].set_xlabel("f1 expected failure cost"); ax[0].set_ylabel("f2 expected maintenance cost"); ax[0].legend(fontsize=8); ax[0].set_title(f"Fleet {a.fleet}: Pareto set found by NSGA-II")
plt.colorbar(sc, ax=ax[0], label="f3 busiest week (hours)")
load = np.zeros(H + 1)
np.add.at(load, w[w > 0], hours[w > 0])
ax[1].bar(range(1, H + 1), load[1:], color="#1f6fb4"); ax[1].axhline(72, ls="--", c="k", lw=1)
ax[1].set_xlabel("week"); ax[1].set_ylabel("planned job hours"); ax[1].set_title("Workload of the chosen schedule (dashed = 3 crews x 24 h)")
plt.tight_layout(); plt.savefig(f"{out}/demo_pareto_{tag}.png", dpi=150)
print(f"\nSaved: {out}/demo_schedule_{tag}.csv, demo_comparison_{tag}.csv, demo_pareto_{tag}.png")
