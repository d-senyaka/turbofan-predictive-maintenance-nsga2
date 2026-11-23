import sys, json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold

raw, out = sys.argv[1], sys.argv[2]
SEED = 42
CAP = 125
QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def load(name):
    return pd.read_csv(f"{raw}/{name}", sep=r"\s+", header=None, names=cols)


tr = load("train_FD001.txt")
te = load("test_FD001.txt")
rul_true = pd.read_csv(f"{raw}/RUL_FD001.txt", header=None, names=["rul"]).rul.values

tr["rul"] = tr.groupby("unit").cycle.transform("max") - tr.cycle

# --- data-driven sensor selection (train only): drop constant and |corr with RUL| < 0.2
cand = [c for c in cols if c.startswith("s")] + ["op1", "op2", "op3"]
std = tr[cand].std()
cand = [c for c in cand if std[c] > 1e-6]
corr = tr[cand + ["rul"]].corr()["rul"].drop("rul")
SENS = [c for c in cand if abs(corr[c]) >= 0.2]
print("sensors used (%d):" % len(SENS), SENS)


def feats(df):
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")
    parts = {"unit": df.unit.values, "cycle": df.cycle.values}
    for s in SENS:
        parts[s] = df[s].values
        parts[f"{s}_m10"] = g[s].transform(lambda x: x.rolling(10, min_periods=1).mean()).values
        parts[f"{s}_m30"] = g[s].transform(lambda x: x.rolling(30, min_periods=1).mean()).values
    return pd.DataFrame(parts, index=df.index), df


Xtr, trs = feats(tr)
ytr = np.minimum(trs.rul.values, CAP)
FEATS = [c for c in Xtr.columns if c not in ("unit",)]
print("n features:", len(FEATS))

# test: features at the LAST observed cycle of each engine
Xte_all, tes = feats(te)
Xte = Xte_all.groupby("unit").tail(1).sort_values("unit")
assert len(Xte) == len(rul_true) == 100

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def fit_q(X, y):
    return {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **PARAMS).fit(X[FEATS], y) for q in QS}


def pred_q(models, X):
    P = np.column_stack([models[q].predict(X[FEATS]) for q in QS])
    P = np.sort(P, axis=1)           # fix quantile crossing
    return np.clip(P, 0, CAP)


# --- out-of-fold predictions at random cut points (grouped by ENGINE)
rng = np.random.default_rng(SEED)
life = trs.groupby("unit").cycle.max()
cuts = []
for u, L in life.items():
    for c in rng.integers(31, L, size=10):      # cut at cycle c -> true RUL = L - c
        cuts.append((u, int(c)))
cuts = pd.DataFrame(cuts, columns=["unit", "cycle"])
cuts["true_rul"] = cuts.unit.map(life) - cuts.cycle
Xcut = Xtr.reset_index().merge(cuts, on=["unit", "cycle"]).set_index("index")

units = Xtr.unit.values
oof = np.full((len(Xcut), len(QS)), np.nan)
gkf = GroupKFold(n_splits=5)
cut_units = Xcut.unit.values
for k, (a, b) in enumerate(gkf.split(Xtr, ytr, groups=units)):
    held = set(np.unique(units[b]))
    models = fit_q(Xtr.iloc[a], ytr[a])
    m = np.array([u in held for u in cut_units])
    oof[m] = pred_q(models, Xcut[m])
    print("fold", k, "done")
assert not np.isnan(oof).any()
t_cap = np.minimum(Xcut.true_rul.values, CAP)


def calibrated(P, k_lo, k_hi):
    med = P[:, 3:4]
    d = P - med
    d = np.where(d < 0, k_lo * d, k_hi * d)
    return np.clip(med + d, 0, CAP)


def frac_below(P, t, j):
    """fraction of truths <= predicted quantile j, using only rows where that quantile is NOT clipped at the cap"""
    m = P[:, j] < CAP - 0.5
    return float(np.mean(t[m] <= P[m, j])), int(m.sum())


LOW = [0, 1, 2]      # q05, q10, q25
HIGH = [4, 5]        # q75, q90
grid = np.linspace(0.5, 3.0, 251)


def best_k(P, t, idx, side):
    losses = []
    for k in grid:
        C = calibrated(P, k, 1.0) if side == "lo" else calibrated(P, 1.0, k)
        losses.append(sum(abs(frac_below(C, t, j)[0] - QS[j]) for j in idx))
    return float(grid[int(np.argmin(losses))])


k_lo = best_k(oof, t_cap, LOW, "lo")
k_hi = best_k(oof, t_cap, HIGH, "hi")
print(f"calibration factors from OOF: lower tail k_lo={k_lo:.2f}, upper tail k_hi={k_hi:.2f}")

# --- final model on all train engines, evaluate on test last cycle
final = fit_q(Xtr, ytr)
Pte = pred_q(final, Xte)
Pte_cal = calibrated(Pte, k_lo, k_hi)
oof_cal = calibrated(oof, k_lo, k_hi)
med = Pte[:, 3]
err = med - rul_true
rmse = float(np.sqrt(np.mean(err ** 2)))
mae = float(np.mean(np.abs(err)))
nasa = float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))
t_te_cap = np.minimum(rul_true, CAP)
oof_rmse = float(np.sqrt(np.mean((oof[:, 3] - t_cap) ** 2)))
print(f"TEST (last cycle, 100 engines): RMSE={rmse:.2f} MAE={mae:.2f} NASA score={nasa:.0f}")
print(f"OOF (random cut points, capped truth) RMSE={oof_rmse:.2f}")

rows = []
for j, q in enumerate(QS):
    r = dict(q=q)
    for name, P, t in [("oof_raw", oof, t_cap), ("oof_cal", oof_cal, t_cap), ("test_raw", Pte, t_te_cap), ("test_cal", Pte_cal, t_te_cap)]:
        f, n = frac_below(P, t, j)
        r[name] = f
        r[name + "_n"] = n
    rows.append(r)
cal = pd.DataFrame(rows)
print("\nFraction of truth below each predicted quantile (unclipped rows only; ideal = q; _n = rows used):")
print(cal.round(3).to_string(index=False))

# --- save
df = pd.DataFrame(Pte_cal, columns=[f"q{int(q*100):02d}" for q in QS])
df.insert(0, "unit", Xte.unit.values)
df["true_rul"] = rul_true
df["observed_cycles"] = Xte.cycle.values
df.to_csv(f"{out}/fd001_test_rul_quantiles_calibrated.csv", index=False)
json.dump(dict(cap=CAP, qs=QS, k_lo=k_lo, k_hi=k_hi, sensors=SENS, rmse=rmse, mae=mae, nasa=nasa),
          open(f"{out}/fd001_rul_model_summary.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
order = np.argsort(rul_true)
x = np.arange(100)
ax[0].fill_between(x, Pte_cal[order, 0], Pte_cal[order, -1], alpha=0.25, label="calibrated 90% interval")
ax[0].plot(x, Pte_cal[order, 3], lw=1, label="median prediction")
ax[0].scatter(x, np.minimum(rul_true, CAP)[order], s=8, c="k", label="true RUL (capped)")
ax[0].set_title("FD001 test engines sorted by true RUL"); ax[0].set_xlabel("engine (sorted)"); ax[0].set_ylabel("RUL (cycles)")
ax[0].legend(fontsize=8)
ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[1].plot(cal.q, cal.test_raw, "o-", label="test raw")
ax[1].plot(cal.q, cal.test_cal, "s-", label="test calibrated")
ax[1].plot(cal.q, cal.oof_cal, "^-", label="OOF calibrated")
ax[1].set_title("Quantile calibration"); ax[1].set_xlabel("predicted quantile"); ax[1].set_ylabel("observed fraction below")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{out}/fd001_rul_model_calibration.png", dpi=110)
print("saved")
