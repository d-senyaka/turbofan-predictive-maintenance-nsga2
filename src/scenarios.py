import sys, json
import numpy as np
import pandas as pd

out = sys.argv[1]
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else None   # cycles per planning week
S = 200            # scenarios per engine
N = 50             # engines per fleet
H = 12             # horizon in weeks
CAP_SLOTS = 6      # 3 crews x 2 jobs per week
FLEET_SEEDS = [1, 2, 3, 4, 5]

df = pd.read_csv(f"{out}/fd001_test_rul_quantiles_calibrated.csv")
summ = json.load(open(f"{out}/fd001_rul_model_summary.json"))
CAP = summ["cap"]
QS = np.array(summ["qs"])
Q = df[[f"q{int(q*100):02d}" for q in QS]].values       # (100, 7) calibrated quantiles in cycles
true_rul = df.true_rul.values


def sample_cycles(q_row, u):
    """inverse-CDF sampling: piecewise-linear through the 7 quantiles, tails extended linearly, clipped to [1, CAP]"""
    lo = q_row[0] - (q_row[1] - q_row[0])
    hi = q_row[-1] + (q_row[-1] - q_row[-2])
    knots_u = np.concatenate([[0.0], QS, [1.0]])
    knots_v = np.concatenate([[lo], q_row, [hi]])
    knots_v = np.maximum.accumulate(np.clip(knots_v, 1, CAP))
    return np.interp(u, knots_u, knots_v)


def fleet_idx(seed):
    return np.random.default_rng(seed).choice(100, size=N, replace=False)


# ---- scan of scales
print("Scale scan (avg over 5 fleets). 'binds' = max over weeks of (cumulative engines due by median forecast - cumulative crew slots)")
print("scale | horizon(cyc) | at-risk by TRUE RUL | at-risk by median forecast | max cumulative excess demand over capacity")
for sc in [4, 5, 6, 7, 8, 10]:
    r_true, r_med, excess = [], [], []
    for sd in FLEET_SEEDS:
        ix = fleet_idx(sd)
        r_true.append(np.mean(true_rul[ix] <= H * sc))
        r_med.append(np.mean(Q[ix, 3] <= H * sc))
        wk = np.ceil(Q[ix, 3] / sc)
        ex = max(np.sum(wk <= w) - CAP_SLOTS * w for w in range(1, H + 1))
        excess.append(ex)
    print(f"{sc:5d} | {H*sc:12d} | {np.mean(r_true):19.2f} | {np.mean(r_med):26.2f} | {np.mean(excess):6.1f} (max {max(excess)})")

if SCALE is None:
    sys.exit(0)

# ---- generate scenarios for the chosen scale
print(f"\nGenerating scenarios: scale={SCALE} cycles/week, {S} scenarios x {N} engines, fleets {FLEET_SEEDS}")
rows = []
for sd in FLEET_SEEDS:
    ix = fleet_idx(sd)
    rng = np.random.default_rng(1000 + sd)
    U = rng.uniform(0, 1, size=(S, N))                       # common random numbers: fixed once, reused by every fitness call
    cyc = np.column_stack([sample_cycles(Q[ix[j]], U[:, j]) for j in range(N)])   # (S, N) failure time in cycles
    weeks = cyc / SCALE                                       # continuous failure time in weeks
    fail_week = np.where(weeks <= H, np.ceil(weeks), H + 1).astype(int)   # 1..12, or 13 = survives horizon
    np.savez(f"{out}/fleet{sd}_scenarios.npz", engine_rows=ix, cycles=cyc, weeks=weeks, fail_week=fail_week,
             true_rul_cycles=true_rul[ix], median_cycles=Q[ix, 3], scale=SCALE)
    pd.DataFrame({"fleet_seed": sd, "engine_unit": df.unit.values[ix], "true_rul_cycles": true_rul[ix],
                  "q05": Q[ix, 0], "q50": Q[ix, 3], "q95": Q[ix, 6]}).to_csv(f"{out}/fleet{sd}_engines.csv", index=False)
    p_fail = np.mean(fail_week <= H, axis=0)
    rows.append(dict(fleet=sd, mean_engines_failing_in_horizon=float(np.mean(np.sum(fail_week <= H, axis=1))),
                     engines_with_p_fail_gt_50pct=int(np.sum(p_fail > 0.5)),
                     engines_with_p_fail_between_5_and_95=int(np.sum((p_fail > 0.05) & (p_fail < 0.95))),
                     true_engines_failing_in_horizon=int(np.sum(true_rul[ix] <= H * SCALE))))
print(pd.DataFrame(rows).to_string(index=False))

# ---- validate scenario distributions against the TRUE RUL of all 100 test engines
u_true = []
cover90 = []
lower5 = []
rng = np.random.default_rng(7)
for i in range(100):
    smp = sample_cycles(Q[i], rng.uniform(0, 1, 2000))
    t = min(true_rul[i], CAP)
    u_true.append(np.mean(smp <= t))
    cover90.append(np.percentile(smp, 5) <= t <= np.percentile(smp, 95))
    lower5.append(t < np.percentile(smp, 5))
u_true = np.array(u_true)
print("\nScenario-distribution check vs true RUL, all 100 test engines (2000 samples each):")
print(f"  90% scenario interval contains truth: {np.mean(cover90):.2f}  (ideal ~0.90; truth is capped at {CAP}, so engines at the cap count as covered)")
print(f"  truth below scenario 5th percentile (failure earlier than almost all scenarios): {np.mean(lower5):.2f} (ideal ~0.05)")
print("  PIT histogram (10 bins, flat = well calibrated):", np.histogram(u_true, bins=10, range=(0, 1))[0].tolist())
