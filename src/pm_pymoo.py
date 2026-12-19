"""NSGA-II for the maintenance-scheduling problem, built on the pymoo framework (pymoo.org).

pymoo supplies the algorithm itself: non-dominated sorting, crowding distance, binary tournament selection,
elitist survival, uniform crossover and the generation loop. We plug in the problem-specific parts:
  MaintenanceProblem  - the 3 objectives (f1 failure cost, f2 maintenance cost, f3 peak weekly hours),
                        evaluated by replaying each schedule on the 200 failure scenarios (pm_core.Sim)
  WeekSampling        - initial population: the baseline plans B1, B2, B3 (+ mutated copies) and forecast-informed schedules
  MoveMutation        - Poisson-many problem moves (shift a week, drop a job, resample near the forecast, swap two engines)
  CapacityRepair      - at most 3 planned jobs per week (the hard constraint), applied after crossover and mutation
Chromosome: one integer per engine, service week 0..12 (0 = not serviced).
"""
import numpy as np
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.optimize import minimize

from pm_core import H, repair, plan_rule, plan_hungarian
from nsga2 import Problem as MoveHelper, pareto_front        # reuses the problem moves (informed_w, mutate) and front filter


class MaintenanceProblem(Problem):
    def __init__(self, sim):
        super().__init__(n_var=sim.N, n_obj=3, xl=0, xu=H, vtype=int)
        self.sim = sim
        self.helper = MoveHelper(sim)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.rint(X).astype(int)
        F = np.empty((len(X), 3))
        for k, w in enumerate(X):
            r = self.sim.evaluate(w)
            F[k] = r["f1"], r["f2"], r["f3"]
        out["F"] = F


class CapacityRepair(Repair):
    def _do(self, problem, X, **kwargs):
        X = np.rint(X).astype(int)
        return np.array([repair(w, problem.sim.hours)[0] for w in X])


class MoveMutation(Mutation):
    def __init__(self, lam=1.0):
        super().__init__(prob=1.0)
        self.lam = lam

    def _do(self, problem, X, **kwargs):
        rng = kwargs.get("random_state") or np.random.default_rng()      # pymoo's own seeded generator, so a fixed seed reproduces the run
        X = np.rint(X).astype(int)
        for w in X:
            for _ in range(rng.poisson(self.lam)):
                problem.helper.mutate(w, rng)
        return X


class WeekSampling(Sampling):
    def __init__(self, seeded=True):
        super().__init__()
        self.seeded = seeded

    def _do(self, problem, n_samples, **kwargs):
        rng = kwargs.get("random_state") or np.random.default_rng()
        sim, hlp = problem.sim, problem.helper
        pop = []
        if self.seeded:
            for w0, _ in (plan_rule(sim, 50), plan_rule(sim, 20), plan_hungarian(sim)):
                pop.append(w0)
                for _ in range(5):
                    w = w0.copy()
                    for _ in range(3):
                        hlp.mutate(w, rng)
                    pop.append(repair(w, sim.hours)[0])
        while len(pop) < n_samples:
            pop.append(hlp.random_individual(rng, "informed")[0])
        return np.array(pop[:n_samples])


def run_pymoo_nsga2(sim, pop=200, gens=100, pc=0.6, lam=1.0, seed=0, seeded=True, verbose=False):
    """Returns the Pareto set: X (schedules, shape (k,N)) and F (objectives, shape (k,3))."""
    problem = MaintenanceProblem(sim)
    algo = NSGA2(pop_size=pop, sampling=WeekSampling(seeded), crossover=UniformCrossover(prob=pc),
                 mutation=MoveMutation(lam), repair=CapacityRepair(), eliminate_duplicates=True)
    res = minimize(problem, algo, ("n_gen", gens), seed=seed, verbose=verbose)
    X = np.rint(res.X).astype(int)
    F = np.asarray(res.F)
    idx = pareto_front(F)
    return X[idx], F[idx], res.algorithm.evaluator.n_eval
