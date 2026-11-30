"""Synthetic two-stage facility instances (five binary first-stage decisions,
three customer types, three demand scenarios) and their exact action-by-scenario
cost tables.

Each instance is a capacitated transportation recourse model:

    Q_s(x) = max_{pi, mu} { dem_s' pi - (cap * x)' mu :
                            pi_j - mu_i <= ship_ij,  0 <= pi_j <= 20,  mu >= 0 },

which is the dual of the shortfall-penalized shipping problem (unmet demand costs
20 per unit). All 2^5 = 32 first-stage actions are enumerated, so the cost table is

    C[a, s] = fixed' x^a + Q_s(x^a).
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
BASE = json.loads((ROOT / "data" / "base_instance.json").read_text())
N_FACILITIES, N_CUSTOMERS, N_SCENARIOS = 5, 3, 3
PENALTY = 20.0


def _base_parameters(n):
    """Base capacities, shipping costs and fixed costs for n facilities."""
    cap = np.array(BASE["capacities"], float)
    ship = np.array(BASE["shipping_costs"], float)
    fixed = np.array([18, 21, 17, 20], float)
    if n > 4:
        rng = np.random.default_rng(20261113 + n)
        cap = np.r_[cap, rng.uniform(10, 17, n - 4).round(2)]
        ship = np.vstack([ship, rng.uniform(2, 8, (n - 4, ship.shape[1])).round(2)])
        fixed = np.r_[fixed, rng.uniform(16, 26, n - 4).round(2)]
    return cap, ship, fixed


def generate(seed, n=N_FACILITIES, J=N_CUSTOMERS, S=N_SCENARIOS):
    """Capacities, fixed costs, shipping costs and scenario demands for one seed."""
    cap, _, fixed = _base_parameters(n)
    rng = np.random.default_rng(seed)
    cap = np.maximum(5, cap * rng.uniform(0.70, 1.30, n))      # capacity perturbation
    fixed = np.maximum(3, fixed * rng.uniform(0.75, 1.35, n))  # fixed-cost perturbation
    rng = np.random.default_rng(seed + 1234)
    ship = rng.uniform(1.0, 12.0, (n, J))                      # shipping costs
    n_base_scenarios = np.asarray(BASE["demands"]).shape[0]
    dem = rng.uniform(3.0, 15.0, (n_base_scenarios, J))[:S]    # scenario demands
    return cap, fixed, ship, dem


def ground_metric(dem):
    """Euclidean distance between standardized scenario demand vectors, scaled so
    that the median off-diagonal entry equals one."""
    z = dem / np.maximum(np.std(dem, axis=0), 1e-8)
    D = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    np.fill_diagonal(D, 0.0)
    S = len(D)
    return D / max(np.median(D[np.triu_indices(S, 1)]), 1e-9)


def cost_instance(seed):
    """Return the 32 x 3 cost table C and the 3 x 3 ground-cost matrix D."""
    n, J, S = N_FACILITIES, N_CUSTOMERS, N_SCENARIOS
    cap, fixed, ship, dem = generate(seed)
    A = np.zeros((n * J, J + n))
    for i in range(n):
        for j in range(J):
            A[i * J + j, j] = 1.0
            A[i * J + j, J + i] = -1.0
    b = ship.reshape(-1)
    xs = np.array([[float((a >> j) & 1) for j in range(n)] for a in range(1 << n)])
    C = np.empty((len(xs), S))
    for a, x in enumerate(xs):
        for s in range(S):
            res = linprog(np.r_[-dem[s], cap * x], A_ub=A, b_ub=b,
                          bounds=[(0, PENALTY)] * J + [(0, None)] * n, method="highs")
            if not res.success:
                raise RuntimeError(res.message)
            C[a, s] = float(x @ fixed - res.fun)
    return C, ground_metric(dem)
