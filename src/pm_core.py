"""Core of the predictive-maintenance scheduling problem: simulator, repair operator, baselines.

A schedule is one integer vector over the N engines:
    w[i] in {0..12}  service week (0 = not serviced in the horizon)
Service happens at the START of week w[i] and fully restores the engine.
There are 3 crews doing at most ONE job each per week, so at most 3 planned jobs per week. The crews are identical,
so they are NOT genes: after a schedule is repaired, crews are assigned by a balancing step (c[i], used only for the
roster and the crew-gap metric).
When an engine fails unplanned it joins an emergency-repair queue that is served by the crew slots
NOT used by planned jobs that week (one repair per free slot, repair finishes at the end of the week).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

H = 12            # planning weeks
N_CREWS = 3
PARAMS = dict(
    C_f=100.0,    # fixed cost of an unplanned failure
    c_dt=25.0,    # cost per week of downtime
    C_s=20.0,     # fixed cost of a planned service
    v=2.0,        # cost per week of remaining life thrown away by servicing early
    M=40.0,       # risk-aversion penalty per unit of failure probability above rho (per engine)
    rho=0.10,     # tolerated probability of failing before service
    D0=1.0,       # assumed repair delay (weeks) used ONLY by the Hungarian baseline, which cannot model the queue
)


class Sim:
    """T: (S,N) failure times in weeks (S scenarios). hours: (N,) job hours."""

    def __init__(self, T, hours, params=None):
        self.p = dict(PARAMS, **(params or {}))
        self.T = np.asarray(T, float)
        self.F = np.where(self.T <= H, np.ceil(self.T), H + 1).astype(int)   # failure week 1..12, 13 = survives
        self.hours = np.asarray(hours, float)
        self.S, self.N = self.T.shape

    def evaluate(self, w, c=None, use_pen=True):
        p, F, T = self.p, self.F, self.T
        wpos = w > 0
        weff = np.where(wpos, w, H + 1)
        U = F < weff[None, :]                          # unplanned failure (before its service week, or never serviced)
        X = wpos[None, :] & (F >= w[None, :])          # planned job actually executed (engine still alive)
        Fu = np.where(U, F, 0)
        Xw = np.where(X, w[None, :], 0)
        Q = np.zeros(self.S)
        down_q = np.zeros(self.S)
        for t in range(1, H + 1):
            A = (Fu == t).sum(1)                       # new failures this week
            free = N_CREWS - (Xw == t).sum(1)          # crew slots not used by planned jobs
            avail = Q + A
            Q = avail - np.minimum(avail, free)        # still down at end of week
            if t < H:
                down_q += Q
        down = np.where(U, F - T, 0.0).sum(1) + down_q  # engine-weeks of downtime
        nfail = U.sum(1)
        f1s = p["C_f"] * nfail + p["c_dt"] * down
        Lrem = np.maximum(T - (w[None, :] - 1), 0.0)
        f2s = (X * (p["C_s"] + p["v"] * Lrem)).sum(1)
        pen = p["M"] * np.maximum(0.0, U.mean(0) - p["rho"]).sum() if use_pen else 0.0
        wk = np.zeros(H + 1)
        np.add.at(wk, w[wpos], self.hours[wpos])         # planned hours in each week
        crew_gap = np.nan
        if c is not None:                                  # roster metric only, not an objective
            hrs = np.zeros(N_CREWS)
            np.add.at(hrs, c[wpos], self.hours[wpos])
            crew_gap = float(hrs.max() - hrs.min())
        return dict(f1=f1s.mean() + pen, f2=f2s.mean(), f3=float(wk.max()), crew_gap=crew_gap,
                    fail=nfail.mean(), down=down.mean(), planned=int(wpos.sum()),
                    executed=X.sum(1).mean(), money=f1s.mean() + f2s.mean())


def assign_crews(w, hours=None):
    """Roster step: within each week the heaviest job goes to the currently least-loaded crew."""
    c = np.zeros(len(w), int)
    load = np.zeros(N_CREWS)
    for t in range(1, H + 1):
        idx = np.flatnonzero(w == t)
        if hours is not None:
            idx = idx[np.argsort(-hours[idx], kind="stable")]
        for crew, i in zip(np.argsort(load, kind="stable")[:len(idx)], idx):
            c[i] = crew
            load[crew] += hours[i] if hours is not None else 1.0
    return c


def repair(w, hours=None):
    """Make a schedule feasible: at most N_CREWS jobs per week. An overfull week sends its extra jobs (latest in the
    vector first) to the nearest week with room (earlier week preferred), else the job is dropped (w = 0).
    Returns (w, c) where c is the balanced crew roster."""
    w = w.copy()
    count = np.zeros(H + 2, int)
    for i in np.argsort(np.where(w > 0, w, 99), kind="stable"):
        if w[i] == 0:
            continue
        wi = int(w[i])
        if count[wi] < N_CREWS:
            count[wi] += 1
            continue
        placed = False
        for d in range(1, H):
            for wj in (wi - d, wi + d):
                if 1 <= wj <= H and count[wj] < N_CREWS:
                    w[i] = wj
                    count[wj] += 1
                    placed = True
                    break
            if placed:
                break
        if not placed:
            w[i] = 0
    return w, assign_crews(w, hours)


def job_hours(T, scale):
    """Heavier overhaul for engines that look more degraded (planning-time median forecast)."""
    cyc50 = np.median(T, axis=0) * scale
    return np.where(cyc50 <= 30, 24.0, np.where(cyc50 <= 70, 16.0, 8.0))


# ---------------- baselines ----------------
def plan_none(sim):
    return np.zeros(sim.N, int), np.zeros(sim.N, int)


def plan_rule(sim, q):
    """Service one week before the q-th percentile predicted failure week (if within the horizon)."""
    Tq = np.percentile(sim.T, q, axis=0)
    due = np.ceil(Tq).astype(int)
    w = np.where(due <= H, np.maximum(1, due - 1), 0)
    return repair(w, sim.hours)


def plan_hungarian(sim):
    """Exact optimum of the SEPARABLE problem (engines independent, fixed repair delay D0, no repair queue)."""
    p, F, T = sim.p, sim.F, sim.T
    fail_cost = p["C_f"] + p["c_dt"] * p["D0"]
    C = np.zeros((sim.N, N_CREWS * H + sim.N))
    for t in range(1, H + 1):
        pf = F < t
        cost_t = (pf * fail_cost + (~pf) * (p["C_s"] + p["v"] * np.maximum(T - (t - 1), 0))).mean(0)
        cost_t = cost_t + p["M"] * np.maximum(0, pf.mean(0) - p["rho"])
        for k in range(N_CREWS):
            C[:, (t - 1) * N_CREWS + k] = cost_t
    pf0 = F <= H
    C[:, N_CREWS * H:] = (pf0.mean(0) * fail_cost + p["M"] * np.maximum(0, pf0.mean(0) - p["rho"]))[:, None]
    rows, cols = linear_sum_assignment(C)
    w = np.zeros(sim.N, int)
    for i, j in zip(rows, cols):
        if j < N_CREWS * H:
            w[i] = j // N_CREWS + 1                          # the solver's crew choice among tied slots is arbitrary: ignore it
    return w, assign_crews(w, sim.hours)


def hill_climb(sim, w, c, iters, rng):
    """Headroom probe: simple (1+1) search on f1+f2 using the full simulator. Not the final algorithm."""
    w, c = repair(w, sim.hours)
    r = sim.evaluate(w)
    best = r["f1"] + r["f2"]
    for _ in range(iters):
        w2 = w.copy()
        i = rng.integers(sim.N)
        u = rng.random()
        if u < 0.5:
            w2[i] = int(np.clip(w2[i] + rng.integers(-3, 4), 0, H))
        elif u < 0.65:
            w2[i] = 0
        elif u < 0.8:
            w2[i] = rng.integers(1, H + 1)
        else:
            j = rng.integers(sim.N)
            w2[i], w2[j] = w2[j], w2[i]
        w2, c2 = repair(w2, sim.hours)
        r2 = sim.evaluate(w2)
        if r2["f1"] + r2["f2"] < best:
            w, c, best = w2, c2, r2["f1"] + r2["f2"]
    return w, c
