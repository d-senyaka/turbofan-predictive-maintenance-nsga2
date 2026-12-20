"""Tests for the core of the solution. Run from the project folder with:   python src\\test_core.py
(or with pytest if installed:  python -m pytest src\\test_core.py)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pm_core import Sim, repair, assign_crews, plan_rule, plan_hungarian, job_hours, hill_climb, H, N_CREWS
from nsga2 import nd_sort, crowding, pareto_front, hypervolume, Problem
from pm_pymoo import run_pymoo_nsga2


def tiny_sim(T, hours=None):
    T = np.asarray(T, float)
    return Sim(T, np.full(T.shape[1], 8.0) if hours is None else hours)


# ---------------- the simulator, checked by hand
def test_no_plan_single_failure():
    sim = tiny_sim([[3.5]])                                # fails in week 4 (failure week = ceil(3.5)), horizon 12
    r = sim.evaluate(np.array([0]))
    # failure at 3.5 -> repaired at the end of week 4: downtime (4-3.5) + queue 0 = 0.5 engine-weeks; no penalty term yet
    assert r["fail"] == 1 and abs(r["down"] - 0.5) < 1e-9
    assert abs(r["money"] - (100 + 25 * 0.5)) < 1e-9 and r["f2"] == 0

def test_planned_service_before_failure_costs_maintenance_only():
    sim = tiny_sim([[6.0]])
    r = sim.evaluate(np.array([3]))                        # serviced at the start of week 3, engine alive
    assert r["fail"] == 0 and r["down"] == 0
    assert abs(r["f2"] - (20 + 2 * (6.0 - 2))) < 1e-9     # C_s + v * remaining life (T - (w-1))

def test_service_after_failure_is_not_executed():
    sim = tiny_sim([[2.5]])
    r = sim.evaluate(np.array([5]))                        # engine dies in week 3, before its planned week 5
    assert r["fail"] == 1 and r["f2"] == 0

def test_emergency_queue_when_all_crews_busy():
    # 4 engines fail in week 1, 3 crews: 1 engine waits one extra week. Nothing planned, so all 3 slots are free.
    sim = tiny_sim([[0.5, 0.5, 0.5, 0.5]])
    r = sim.evaluate(np.zeros(4, int))
    # downtime: each failed engine is down 0.5 week in week 1, plus 1 engine still down at the end of week 1 (queue = 1, counted for t=1..11 until served in week 2)
    assert abs(r["down"] - (4 * 0.5 + 1)) < 1e-9

def test_planned_jobs_use_crew_slots_that_repairs_need():
    # engines 0-2 are serviced in week 1 (all 3 slots), engine 3 fails in week 1 -> waits until week 2
    sim = tiny_sim([[5, 5, 5, 0.5]])
    r = sim.evaluate(np.array([1, 1, 1, 0]))
    assert abs(r["down"] - (0.5 + 1)) < 1e-9

def test_peak_hours_objective():
    sim = tiny_sim([[9, 9, 9]], hours=np.array([24.0, 16.0, 8.0]))
    assert sim.evaluate(np.array([2, 2, 3]))["f3"] == 40.0     # week 2 holds 24 + 16 hours
    assert sim.evaluate(np.array([0, 0, 0]))["f3"] == 0.0

def test_risk_penalty_only_above_tolerance():
    T = np.full((10, 1), 20.0); T[0, 0] = 1.5                # 10% of scenarios fail in week 2, the rest survive
    sim = tiny_sim(T)
    r_ok = sim.evaluate(np.array([0]), use_pen=True); r_no = sim.evaluate(np.array([0]), use_pen=False)
    assert abs(r_ok["f1"] - r_no["f1"]) < 1e-9                # p = 0.10 = rho, so no penalty
    T[1, 0] = 1.5                                            # now 20% fail
    sim = tiny_sim(T)
    assert sim.evaluate(np.array([0]))["f1"] - sim.evaluate(np.array([0]), use_pen=False)["f1"] > 0


# ---------------- constraints and operators
def test_repair_enforces_capacity_and_keeps_range():
    rng = np.random.default_rng(0)
    hrs = np.full(50, 16.0)
    for _ in range(200):
        w, c = repair(rng.integers(0, H + 1, 50), hrs)
        assert w.min() >= 0 and w.max() <= H
        assert np.bincount(w[w > 0], minlength=H + 1).max() <= N_CREWS
        assert all(len(set(c[w == t])) == len(c[w == t]) for t in range(1, H + 1))     # one job per crew per week

def test_repair_leaves_feasible_plans_alone():
    w = np.array([1, 1, 2, 0, 3])
    assert (repair(w, np.ones(5))[0] == w).all()

def test_assign_crews_balances_hours():
    w = np.array([1, 1, 1, 2, 2, 3])
    h = np.array([24, 24, 24, 16, 8, 8.0])
    c = assign_crews(w, h)
    load = np.bincount(c, weights=h, minlength=N_CREWS)
    assert load.max() - load.min() <= 8


# ---------------- multi-objective machinery
def test_nd_sort_and_pareto_front():
    F = np.array([[1, 5], [2, 4], [3, 3], [3, 5], [4, 4], [5, 1]], float)
    r = nd_sort(F)
    assert list(np.flatnonzero(r == 0)) == [0, 1, 2, 5] and r[3] == 1 and r[4] == 1
    assert sorted(pareto_front(np.vstack([F, F[0]]))) == [0, 1, 2, 5]      # duplicate removed

def test_crowding_boundaries_infinite():
    F = np.array([[1, 5], [2, 3], [3, 2], [5, 1]], float)
    cd = crowding(F, nd_sort(F))
    assert np.isinf(cd[0]) and np.isinf(cd[3]) and np.isfinite(cd[1])

def test_hypervolume_known_values():
    assert abs(hypervolume(np.array([[1, 2], [2, 1]]), (3, 3)) - 3.0) < 1e-12
    assert abs(hypervolume(np.array([[1, 1, 1]]), (2, 2, 2)) - 1.0) < 1e-12
    rng = np.random.default_rng(1); P = rng.random((12, 3)); mc = rng.random((300000, 3))
    mc_est = (P[None] <= mc[:, None]).all(2).any(1).mean()
    assert abs(hypervolume(P, np.ones(3)) - mc_est) < 0.01             # exact value against a Monte Carlo estimate


# ---------------- baselines and the optimiser on a real fleet (skipped if the scenario file is absent)
def _fleet():
    p = os.path.join("outputs", "fleet1_scenarios.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return Sim(d["weeks"], job_hours(d["weeks"], float(d["scale"])))

def test_baselines_feasible_and_ordered():
    sim = _fleet()
    if sim is None:
        print("  (skipped: run from the project folder so outputs/fleet1_scenarios.npz is found)"); return
    cost = lambda w: sum(sim.evaluate(w)[k] for k in ("f1", "f2"))
    w0 = np.zeros(sim.N, int); w1 = plan_rule(sim, 50)[0]; w3 = plan_hungarian(sim)[0]
    for w in (w1, w3):
        assert np.bincount(w[w > 0], minlength=H + 1).max() <= N_CREWS
    assert cost(w3) < cost(w1) < cost(w0)
    w4 = hill_climb(sim, w3, None, 300, np.random.default_rng(0))[0]
    assert cost(w4) <= cost(w3) + 1e-9                                  # hill-climb never accepts a worse plan

def test_nsga2_feasible_reproducible_and_not_worse_than_its_seeds():
    sim = _fleet()
    if sim is None:
        print("  (skipped: scenario file not found)"); return
    X1, F1, _ = run_pymoo_nsga2(sim, pop=60, gens=8, seed=3)
    X2, F2, _ = run_pymoo_nsga2(sim, pop=60, gens=8, seed=3)
    assert np.array_equal(F1, F2) and np.array_equal(X1, X2)              # same seed, same run
    for w, f in zip(X1, F1):
        assert np.bincount(w[w > 0], minlength=H + 1).max() <= N_CREWS and w.min() >= 0 and w.max() <= H
        r = sim.evaluate(w); assert np.allclose([r["f1"], r["f2"], r["f3"]], f)     # stored objectives reproduce
    b3 = plan_hungarian(sim)[0]; rb = sim.evaluate(b3)
    assert (F1[:, 0] + F1[:, 1]).min() <= rb["f1"] + rb["f2"] + 1e-9     # seeded with B3, elitist survival: never worse


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f(); print("PASS", n)
        except Exception as e:
            failed += 1; print("FAIL", n, "->", repr(e))
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
