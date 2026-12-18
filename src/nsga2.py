"""NSGA-II for the maintenance-scheduling problem (written from scratch so every step can be explained).

Chromosome  : one integer vector w: service week 0..12 for each of the N engines (0 = not serviced).
              Crews are identical, so they are assigned afterwards by a balancing step (pm_core.assign_crews).
Objectives  : f1 expected failure cost, f2 expected maintenance cost, f3 peak weekly workload in hours (all minimised).
Selection   : binary tournament on (non-domination rank, crowding distance).
Variation   : uniform crossover (each engine's week comes from one parent), then Poisson-many mutation moves.
Constraints : every child goes through pm_core.repair (at most 3 planned jobs per week).
Survival    : elitist (parents + children), fill by rank, truncate the last front by crowding distance.
"""
import numpy as np
from pm_core import Sim, repair, plan_rule, plan_hungarian, H, N_CREWS


# ------------------------------------------------------------------ multi-objective machinery
def nd_sort(F):
    """Non-domination rank (0 = best front) for an (n,m) array of objectives to minimise."""
    n = len(F)
    le = (F[:, None, :] <= F[None, :, :]).all(2)
    lt = (F[:, None, :] < F[None, :, :]).any(2)
    D = le & lt                                   # D[i, j]: i dominates j
    count = D.sum(0).astype(int)                  # how many solutions dominate j
    rank = np.full(n, -1)
    alive = np.ones(n, bool)
    r = 0
    while alive.any():
        cur = np.flatnonzero(alive & (count == 0))
        rank[cur] = r
        alive[cur] = False
        count -= D[cur].sum(0)
        count[cur] = -1
        r += 1
    return rank


def crowding(F, rank):
    n, m = F.shape
    cd = np.zeros(n)
    for r in np.unique(rank):
        idx = np.flatnonzero(rank == r)
        if len(idx) <= 2:
            cd[idx] = np.inf
            continue
        for k in range(m):
            o = idx[np.argsort(F[idx, k], kind="stable")]
            lo, hi = F[o[0], k], F[o[-1], k]
            cd[o[0]] = cd[o[-1]] = np.inf
            if hi > lo:
                cd[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / (hi - lo)
    return cd


def pareto_front(F):
    """Indices of non-dominated rows, duplicates (same objective vector) removed."""
    r0 = np.flatnonzero(nd_sort(F) == 0)
    _, u = np.unique(np.round(F[r0], 6), axis=0, return_index=True)
    return r0[np.sort(u)]


def hv2d(P, ref):
    P = P[np.argsort(P[:, 0], kind="stable")]
    area, prev = 0.0, ref[1]
    for x, y in P:
        if y < prev:
            area += (ref[0] - x) * (prev - y)
            prev = y
    return area


def hypervolume(F, ref):
    """Exact hypervolume (minimisation) for 2 or 3 objectives; ref is the reference point."""
    F = np.asarray(F, float)
    F = F[(F < np.asarray(ref)).all(1)]
    if len(F) == 0:
        return 0.0
    if F.shape[1] == 2:
        return hv2d(F, ref)
    F = F[np.argsort(F[:, 2], kind="stable")]
    vol = 0.0
    for k in range(len(F)):
        nxt = F[k + 1, 2] if k + 1 < len(F) else ref[2]
        vol += hv2d(F[:k + 1, :2], ref) * (nxt - F[k, 2])
    return vol


# ------------------------------------------------------------------ the problem wrapper
class Problem:
    def __init__(self, sim):
        self.sim = sim
        self.N = sim.N
        pct = np.percentile(sim.T, np.arange(101), axis=0)          # (101, N) failure time percentiles in weeks
        self.due = np.ceil(pct).astype(int)                          # failure week at each percentile

    def informed_w(self, rng, i=None):
        """Service weeks drawn around the forecast: 1 to 3 weeks before the 5th to 70th percentile failure week."""
        if i is None:
            q = rng.integers(5, 71, size=self.N)
            d = self.due[q, np.arange(self.N)] - rng.integers(0, 3, size=self.N)
            w = np.where(d > H, 0, np.maximum(d, 1))
            return np.where(rng.random(self.N) < 0.08, 0, w)
        d = self.due[rng.integers(5, 71), i] - rng.integers(0, 3)
        return 0 if d > H else max(int(d), 1)

    def random_individual(self, rng, init):
        w = rng.integers(0, H + 1, self.N) if init == "uniform" else self.informed_w(rng)
        return repair(w.astype(int), self.sim.hours)

    def mutate(self, w, rng):
        i = rng.integers(self.N)
        u = rng.random()
        if u < 0.40:
            w[i] = int(np.clip(w[i] + rng.integers(-3, 4), 0, H))     # shift the week
        elif u < 0.55:
            w[i] = 0                                                   # drop the job
        elif u < 0.75:
            w[i] = self.informed_w(rng, i)                             # resample near the forecast
        elif u < 0.85:
            w[i] = rng.integers(1, H + 1)                              # random week
        else:
            j = rng.integers(self.N)                                   # swap the weeks of two engines
            w[i], w[j] = w[j], w[i]

    def objectives(self, w):
        r = self.sim.evaluate(w)
        return r["f1"], r["f2"], r["f3"]


# ------------------------------------------------------------------ NSGA-II
def nsga2(prob, pop=100, gens=200, pc=0.9, lam=2.0, seed=0, init="informed", seeded=True):
    rng = np.random.default_rng(seed)
    N, hrs = prob.N, prob.sim.hours
    W = np.zeros((pop, N), int)
    k = 0
    if seeded and init == "informed":
        for w0, _ in (plan_rule(prob.sim, 50), plan_rule(prob.sim, 20), plan_hungarian(prob.sim)):
            W[k] = w0                                          # the three baseline plans, plus lightly mutated copies
            k += 1
            for _ in range(5):
                w = w0.copy()
                for _ in range(3):
                    prob.mutate(w, rng)
                W[k] = repair(w, hrs)[0]
                k += 1
    while k < pop:
        W[k] = prob.random_individual(rng, init)[0]
        k += 1
    F = np.array([prob.objectives(W[i]) for i in range(pop)])
    hist = []
    for g in range(gens):
        rank = nd_sort(F)
        cd = crowding(F, rank)
        a = rng.integers(pop, size=(pop, 2))
        better = (rank[a[:, 0]] < rank[a[:, 1]]) | ((rank[a[:, 0]] == rank[a[:, 1]]) & (cd[a[:, 0]] > cd[a[:, 1]]))
        win = np.where(better, a[:, 0], a[:, 1])
        CW, CF = [], []
        for p in range(0, pop - 1, 2):
            wa, wb = W[win[p]].copy(), W[win[p + 1]].copy()
            if rng.random() < pc:
                m = rng.random(N) < 0.5
                wa[m], wb[m] = W[win[p + 1]][m], W[win[p]][m]
            for w in (wa, wb):
                for _ in range(rng.poisson(lam)):
                    prob.mutate(w, rng)
                w = repair(w, hrs)[0]
                CW.append(w)
                CF.append(prob.objectives(w))
        W2 = np.vstack([W, CW])
        F2 = np.vstack([F, CF])
        rank2 = nd_sort(F2)
        cd2 = crowding(F2, rank2)
        keep = np.lexsort((-cd2, rank2))[:pop]
        W, F = W2[keep], F2[keep]
        hist.append(float((F[:, 0] + F[:, 1]).min()))
    idx = pareto_front(F)
    return dict(F=F[idx], W=W[idx], hist=np.array(hist), evals=pop + gens * (pop // 2) * 2)


def random_search(prob, evals=20100, seed=0):
    """Same evaluation budget, no evolution: forecast-informed random schedules, keep the non-dominated ones."""
    rng = np.random.default_rng(seed)
    Ws, Fs = [], []
    for _ in range(evals):
        w = prob.random_individual(rng, "informed")[0]
        Ws.append(w)
        Fs.append(prob.objectives(w))
    F = np.array(Fs)
    idx = pareto_front(F)
    return dict(F=F[idx], W=np.array(Ws)[idx], hist=np.array([]), evals=evals)
