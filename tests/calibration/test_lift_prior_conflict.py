"""
Calibration cells of the engine's draws under a fitted lift prior when the prior and the data
conflict (roadmap C1.20, docs/dev/derivations/lift-prior-conflict-draws.md, section 8).

Each cell fits `estimate_lift_prior` to K past experiments from a world (N(0, 0.02), N(0, 0.05),
0.005 t with 1.3 degrees of freedom; K = 10, 30, 100; visitors and rate as in
`_lift_prior_history.py`) and draws NEW new experiments at 5,000 or 50,000 visitors an arm whose
true log lift is fixed at 0.1, 0.3 or 0.6: far outside a prior fitted to lifts of a few percent.
For each, `run_probability_analysis` gives `prob_beat_control` with its Monte Carlo standard
error, and quadrature gives the exact posterior probability under the fitted prior (theta_0 on a
grid over both arms' log rates, each component's lift integral around the product of the
component and the likelihood, which under strong conflict lies far out in both). Claim: no experiment's report misses the exact value by more than 4 Monte Carlo
standard errors (floor 1e-4); the largest standardised error is a reference row.

Before C1.20 the engine's draws missed by up to 0.69 in such experiments.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.special import betaln

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from _lift_prior_history import _experiments, _lifts
from foe.bayesian import BayesianEngine, estimate_lift_prior
from foe.core.models import ExperimentInput

pytestmark = pytest.mark.calibration

ENGINE = "lift_prior_conflict"
NEW = 20
N_SAMPLES = 20_000
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
CELLS = [(w, k, n, lift) for w in ("normal_0.02", "normal_0.05", "t1.3_0.005")
         for k in (10, 30, 100) for n in (5_000, 50_000) for lift in (0.1, 0.3, 0.6)]


def exact_beat(n, x0, x1, prior):
    """P(log lift > 0) under Beta(1, 1) arm priors and the mixture lift prior, by quadrature."""
    a = np.array([1.0 + x0, 1.0 + x1])
    b = np.array([1.0 + n - x0, 1.0 + n - x1])
    m = np.log(a / (a + b))
    s = np.sqrt(1.0 / a - 1.0 / (a + b))
    theta = np.linspace((m - 20 * s).min(), min((m + 20 * s).max(), -1e-9), 1201)

    def log_beta(t, ak, bk):
        return ak * t + (bk - 1) * np.log(-np.expm1(t)) - betaln(ak, bk)

    # In log space throughout: under strong conflict the mass lies far out in both arms'
    # densities, where their products underflow.
    l0 = log_beta(theta, a[0], b[0])
    log_tot = np.full(theta.size, -np.inf)
    log_pos = np.full(theta.size, -np.inf)
    for j, t in enumerate(theta):
        c = m[1] - t
        for sc, w in zip(prior.scales, prior.weights):
            if w <= 0:
                continue
            # Around the product of the component and the likelihood: under strong conflict
            # it lies far out in both, and their overlap of +-14 spreads can be empty.
            mid = c * sc ** 2 / (sc ** 2 + s[1] ** 2)
            spread = sc * s[1] / math.sqrt(sc ** 2 + s[1] ** 2)
            lo, hi = mid - 20 * spread, mid + 20 * spread
            for x_lo, x_hi, is_pos in ((lo, min(hi, 0.0), False), (max(lo, 0.0), hi, True)):
                if x_lo >= x_hi:
                    continue
                ell = np.linspace(x_lo, x_hi, 801)
                lf = (log_beta(t + ell, a[1], b[1]) - 0.5 * (ell / sc) ** 2
                      + math.log(w / sc) + l0[j])
                top = lf.max()
                if not np.isfinite(top):
                    continue
                v = top + math.log(np.trapezoid(np.exp(lf - top), ell))
                log_tot[j] = np.logaddexp(log_tot[j], v)
                if is_pos:
                    log_pos[j] = np.logaddexp(log_pos[j], v)
    top = log_tot.max()
    return float(np.trapezoid(np.exp(log_pos - top), theta)
                 / np.trapezoid(np.exp(log_tot - top), theta))


def _compute(cell):
    world, k, n, lift = cell
    cid = cell_id(ENGINE, "cell", world=world, k=k, visitors=n, lift=lift)
    rng = np.random.default_rng(seed_for(cid))
    engine = BayesianEngine(seed=int(rng.integers(2**32)))
    z = []
    for _ in range(NEW):
        visitors = np.exp(rng.uniform(
            math.log(5_000), math.log(100_000), k)).astype(int)
        x0, x1 = _experiments(_lifts(world, k, rng), visitors, rng)
        keep = (x0 > 0) & (x1 > 0)
        prior = estimate_lift_prior(np.column_stack([x0, visitors, x1, visitors])[keep])
        y0, y1 = (int(v) for v in _experiments(np.array(lift), n, rng))
        data = ExperimentInput(visitors=[n, n], conversions=[y0, y1])
        r = engine.run_probability_analysis(
            data, lift_prior=prior, n_samples=N_SAMPLES)[0]
        exact = exact_beat(n, y0, y1, prior)
        z.append(abs(r.prob_beat_control - exact) / \
                 max(r.prob_beat_control_mc_se, 1e-4))
    return np.array(z)


@pytest.fixture(scope="module")
def results():
    if WORKERS > 1:
        with ProcessPoolExecutor(WORKERS) as pool:
            values = list(pool.map(_compute, CELLS))
    else:
        values = [_compute(c) for c in CELLS]
    return dict(zip(CELLS, values))


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: f"{c[0]}-K{c[1]}-n{c[2]}-lift{c[3]}")
def test_reports_match_the_exact_posterior(results, calibration_report, cell):
    world, k, n, lift = cell
    z = results[cell]
    cid = cell_id(ENGINE, "beyond_4_se", world=world, k=k, visitors=n, lift=lift)
    seed = seed_for(cell_id(ENGINE, "cell", world=world, k=k, visitors=n, lift=lift))
    calibration_report.append(evaluate(
        ENGINE, "max_standardised_error", REFERENCE, 0.0, float(z.max()), NEW, seed,
        cell_id(ENGINE, "max_standardised_error",
                world=world, k=k, visitors=n, lift=lift),
    ))
    row = evaluate(ENGINE, "beyond_4_se", AT_MOST, 0.0,
                   float(np.mean(z > 4.0)), NEW, seed, cid)
    calibration_report.append(row)
    assert row.passed, row.message()
