"""
Calibration cells of Lin's adjustment (`run_lin_adjustment`) and of the reduction factor phi
(`calculate_aggregate_variance_factor`, applied by `run_synthesis`), roadmap C1.3.

Lin's adjustment: Monte Carlo, 20,000 replicates a cell, alpha = 0.05 (Dunnett over 3
challengers, roadmap C2.1). The interacted regression fits each arm on its own, so the cells reproduce it per
arm: the fitted mean at the covariate mean over all rows, m = ybar_a + b_a (xbar - xbar_a), and
its HC3 variance sum c_i^2 e_i^2 / (1 - h_i)^2 (docs/dev/design/calibration-gate.md, section
9.1). Every route adds the covariate mean's variance, (b_1 - R b_0)^2 sum (x - xbar)^2 / N^2
(docs/dev/derivations/lin-unequal-arms.md, section 3.4). Binary outcomes are tested with the
skewness-corrected score of that note (section 3.2); its intervals invert the score, so a tail
misses when the score at the true value is beyond the critical value. Other outcomes keep the
HC3 z-test and Fieller's interval. Outcomes:

- binary: the covariate is the number of pre-period sessions, Poisson(2) with the tail lumped
  at SESSIONS_MAX, and the conversion probability rises with it, p (1 + x) / 3, so the mean is
  close to the base rate p. Every quantity depends only on the counts per (sessions, converted)
  pair, so the cells draw those counts from a multinomial and the cost does not depend on the
  number of rows;
- normal: covariate N(0, 1), outcome correlated RHO, mean 0; with SLOPE_SHIFTS the challengers'
  slope differs at equal means (heterogeneous effects);
- lognormal: covariate and outcome lognormal with shape sigma, correlation RHO on the log
  scale, mean 1.

A challenger's lift multiplies its outcome (binary: its conversion probability). Claims:

- false-positive rate, at most alpha, family-wise over 1 or 3 challengers, per alternative;
- `ci` and `ci_relative` (two-sided) at a true lift of 10% and 30%: each tail misses at most
  alpha / 2. An unbounded `ci_relative` covers; an undefined one (`None`) is left out;
- heterogeneous slopes at equal means: each tail of `ci` misses the effect in the population (0)
  at most alpha / 2.

`test_arrays_match_the_engine` checks the arrays against `run_lin_adjustment`.

Reduction factor:

- the mean raw phi of `calculate_aggregate_variance_factor` on binomial daily histories is
  exactly 1 (its n / (n - k) correction), with and without the weekday baseline;
- `run_synthesis` with the applied phi (floored at 1) from a history keeps alpha when every day
  has a rate shock shared by both arms;
- reference rows: `run_synthesis` with phi = 1 - rho^2, a CUPED variance ratio, on unadjusted
  counts (computed exactly). This route exceeds alpha (section 9.3).

Lognormal cells in HEAVY_TAILS fail as every test of means does on heavy tails with unequal arms
(C1.11, section 3.3). Cells in NEAR_TOLERANCE sit within 5 MC standard errors of the tolerance
and are not strict expected failures.

Design: docs/dev/design/calibration-gate.md, section 9.
"""

import functools
import inspect
import itertools
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm, poisson

from _cells import (
    AT_MOST, EXACTLY, REFERENCE, cell_id, evaluate, evaluate_exact, seed_for,
)
from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist.adjustment import (
    calculate_aggregate_variance_factor, run_lin_adjustment,
)
from foe.frequentist.engine import run_synthesis
from foe.frequentist.inference import apply_dunnett
from foe.stats.score import corrected_score, two_sample_score_z

pytestmark = pytest.mark.calibration

ENGINE = "lin"
PHI_ENGINE = "reduction_factor"
ALPHA = 0.05
REPS = 20_000
ROWS_PER_CHUNK = 2_000_000  # values per array held in memory at once
STRICT = "FOE_CALIBRATION_SEED" not in os.environ
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

RHO = 0.7
SESSIONS_MEAN = 2.0
SESSIONS_MAX = 10
BASE_RATES = (0.01, 0.05, 0.20)
BINARY_N = (200, 1_000, 5_000)  # control rows
ROW_N = (200, 1_000)  # control rows, normal and lognormal
RATIOS = (0.25, 1.0, 4.0)  # challenger rows per control row
CHALLENGERS = (1, 3)
ALTERNATIVES = ("two-sided", "greater", "less")
LIFTS = (0.1, 0.3)
SIGMAS = (1.0, 1.5)
SLOPE_SHIFTS = (-0.7, 0.7)  # challenger slope 0 or 1.4 against the control's 0.7
TAILS = ("below", "above")  # the upper limit below the truth, the lower limit above it


def _alpha(ns, alternative="two-sided"):
    """Dunnett's per-comparison level for arms of sizes ns, control first (C2.1)."""
    return apply_dunnett(ALPHA, ns, AlternativeHypothesis(alternative))


def _critical(ns):
    """The two-sided and one-sided critical values at Dunnett's levels."""
    return norm.ppf(1 - _alpha(ns) / 2), norm.ppf(1 - _alpha(ns, "greater"))


# Expected failures, keyed as the cells' parameters. HEAVY_TAILS: more than 5 MC standard errors
# over the tolerance (strict). NEAR_TOLERANCE: clearly above nominal (more than 1 MC SE) and
# within 5 MC standard errors of the tolerance (section 3.2).
HEAVY_TAILS = {
    ('fp', 'lognormal', 1.0, 1000, 0.25, 1, 'less'),
    ('fp', 'lognormal', 1.0, 200, 0.25, 1, 'less'),
    ('fp', 'lognormal', 1.0, 200, 4.0, 1, 'greater'),
    ('fp', 'lognormal', 1.5, 1000, 0.25, 1, 'less'),
    ('fp', 'lognormal', 1.5, 1000, 4.0, 1, 'greater'),
    ('fp', 'lognormal', 1.5, 200, 0.25, 1, 'less'),
    ('fp', 'lognormal', 1.5, 200, 4.0, 1, 'greater'),
    ('tail', 'lognormal', 1.0, 1000, 0.25, 0.1, 'ci', 'below'),
    ('tail', 'lognormal', 1.0, 1000, 0.25, 0.1, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.0, 1000, 0.25, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.0, 1000, 0.25, 0.3, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.0, 200, 0.25, 0.1, 'ci', 'below'),
    ('tail', 'lognormal', 1.0, 200, 0.25, 0.1, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.0, 200, 0.25, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.0, 200, 0.25, 0.3, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.0, 200, 4.0, 0.1, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.0, 200, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.5, 1000, 0.25, 0.1, 'ci', 'below'),
    ('tail', 'lognormal', 1.5, 1000, 0.25, 0.1, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.5, 1000, 0.25, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.5, 1000, 0.25, 0.3, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.5, 1000, 4.0, 0.1, 'ci', 'above'),
    ('tail', 'lognormal', 1.5, 1000, 4.0, 0.1, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.5, 1000, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.5, 200, 0.25, 0.1, 'ci', 'below'),
    ('tail', 'lognormal', 1.5, 200, 0.25, 0.1, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.5, 200, 0.25, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.5, 200, 0.25, 0.3, 'ci_relative', 'below'),
    ('tail', 'lognormal', 1.5, 200, 4.0, 0.1, 'ci', 'above'),
    ('tail', 'lognormal', 1.5, 200, 4.0, 0.1, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.5, 200, 4.0, 0.3, 'ci_relative', 'above'),
}
NEAR_TOLERANCE = {
    ('fp', 'binary', 0.05, 1000, 1.0, 1, 'greater'),
    ('fp', 'binary', 0.05, 200, 0.25, 1, 'less'),
    ('fp', 'binary', 0.05, 5000, 0.25, 1, 'greater'),
    ('fp', 'binary', 0.2, 1000, 0.25, 3, 'greater'),
    ('fp', 'binary', 0.2, 1000, 0.25, 3, 'two-sided'),
    ('fp', 'binary', 0.2, 1000, 4.0, 1, 'less'),
    ('fp', 'binary', 0.2, 200, 0.25, 3, 'greater'),
    ('fp', 'binary', 0.2, 200, 1.0, 1, 'two-sided'),
    ('fp', 'binary', 0.2, 200, 4.0, 1, 'greater'),
    ('fp', 'binary', 0.2, 200, 4.0, 1, 'two-sided'),
    ('fp', 'lognormal', 1.0, 1000, 4.0, 1, 'greater'),
    ('fp', 'lognormal', 1.0, 200, 0.25, 1, 'two-sided'),
    ('fp', 'lognormal', 1.5, 1000, 0.25, 1, 'two-sided'),
    ('fp', 'normal', 0.0, 1000, 0.25, 1, 'two-sided'),
    ('fp', 'normal', 0.0, 1000, 1.0, 1, 'greater'),
    ('slopes', -0.7, 1000, 0.25, 'above'),
    ('slopes', -0.7, 1000, 0.25, 'below'),
    ('slopes', -0.7, 1000, 1.0, 'above'),
    ('slopes', -0.7, 1000, 1.0, 'below'),
    ('slopes', 0.7, 1000, 1.0, 'above'),
    ('slopes', 0.7, 200, 0.25, 'below'),
    ('tail', 'binary', 0.01, 1000, 0.25, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.01, 1000, 0.25, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.01, 1000, 1.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.01, 1000, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.01, 200, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.01, 5000, 1.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.01, 5000, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.01, 5000, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.01, 5000, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.05, 1000, 0.25, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.05, 1000, 0.25, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.05, 1000, 4.0, 0.1, 'ci', 'below'),
    ('tail', 'binary', 0.05, 1000, 4.0, 0.1, 'ci_relative', 'below'),
    ('tail', 'binary', 0.05, 200, 0.25, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.05, 200, 0.25, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.05, 200, 1.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.05, 200, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.05, 200, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.05, 200, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.05, 5000, 1.0, 0.1, 'ci', 'above'),
    ('tail', 'binary', 0.05, 5000, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.05, 5000, 4.0, 0.1, 'ci', 'below'),
    ('tail', 'binary', 0.05, 5000, 4.0, 0.1, 'ci_relative', 'below'),
    ('tail', 'binary', 0.2, 1000, 0.25, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.2, 1000, 0.25, 0.3, 'ci', 'below'),
    ('tail', 'binary', 0.2, 1000, 0.25, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 1000, 0.25, 0.3, 'ci_relative', 'below'),
    ('tail', 'binary', 0.2, 1000, 1.0, 0.1, 'ci', 'below'),
    ('tail', 'binary', 0.2, 1000, 1.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.2, 1000, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 1000, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.2, 1000, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 200, 0.25, 0.1, 'ci', 'below'),
    ('tail', 'binary', 0.2, 200, 0.25, 0.1, 'ci_relative', 'below'),
    ('tail', 'binary', 0.2, 200, 0.25, 0.3, 'ci', 'below'),
    ('tail', 'binary', 0.2, 200, 0.25, 0.3, 'ci_relative', 'below'),
    ('tail', 'binary', 0.2, 200, 1.0, 0.1, 'ci', 'above'),
    ('tail', 'binary', 0.2, 200, 1.0, 0.1, 'ci', 'below'),
    ('tail', 'binary', 0.2, 200, 1.0, 0.1, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 200, 1.0, 0.1, 'ci_relative', 'below'),
    ('tail', 'binary', 0.2, 200, 1.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.2, 200, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 200, 4.0, 0.1, 'ci', 'above'),
    ('tail', 'binary', 0.2, 200, 4.0, 0.1, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 5000, 1.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'binary', 0.2, 5000, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'binary', 0.2, 5000, 4.0, 0.3, 'ci', 'below'),
    ('tail', 'binary', 0.2, 5000, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.0, 1000, 1.0, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.0, 1000, 4.0, 0.1, 'ci', 'above'),
    ('tail', 'lognormal', 1.0, 1000, 4.0, 0.1, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.0, 1000, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'lognormal', 1.0, 1000, 4.0, 0.3, 'ci_relative', 'above'),
    ('tail', 'lognormal', 1.0, 200, 4.0, 0.1, 'ci', 'above'),
    ('tail', 'lognormal', 1.0, 200, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'lognormal', 1.5, 1000, 1.0, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.5, 1000, 4.0, 0.3, 'ci', 'above'),
    ('tail', 'lognormal', 1.5, 200, 1.0, 0.3, 'ci', 'below'),
    ('tail', 'lognormal', 1.5, 200, 4.0, 0.3, 'ci', 'above'),
}


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="no test of means holds at this size without a tail model (C1.11 §3.3)",
            strict=STRICT,
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (section 9)", strict=False)
    return ()


# --------------------------------------------------------------------------------------------
# Lin's adjustment on arrays. Arrays are (replicates, rows) or (replicates, sessions).
# --------------------------------------------------------------------------------------------


def _arm_from_rows(x, y, xbar):
    """Fitted mean at xbar and its HC3 variance, per replicate, from an arm's rows."""
    n = x.shape[1]
    xa = x.mean(axis=1, keepdims=True)
    ya = y.mean(axis=1, keepdims=True)
    dx = x - xa
    sxx = np.einsum("ij,ij->i", dx, dx)[:, None]
    b = np.einsum("ij,ij->i", dx, y - ya)[:, None] / sxx
    e = y - ya - b * dx
    shift = xbar[:, None] - xa
    h = 1.0 / n + dx * dx / sxx
    c = 1.0 / n + shift * dx / sxx
    v = np.einsum("ij,ij->i", c * c, (e / (1.0 - h)) ** 2)
    return (ya + b * shift)[:, 0], v, b[:, 0]


SESSIONS = np.arange(SESSIONS_MAX + 1, dtype=float)


def _arm_from_counts(counts, xbar):
    """The same from counts of shape (replicates, sessions, 2): rows with x sessions and
    outcome 0 or 1."""
    nx = counts.sum(axis=2).astype(float)
    ones = counts[:, :, 1].astype(float)
    n = nx.sum(axis=1, keepdims=True)
    xa = (nx * SESSIONS).sum(axis=1, keepdims=True) / n
    ya = ones.sum(axis=1, keepdims=True) / n
    dx = SESSIONS - xa
    sxx = (nx * dx * dx).sum(axis=1, keepdims=True)
    ok = sxx > 0
    sxx_safe = np.where(ok, sxx, 1.0)
    b = np.where(ok, (dx * (ones - ya * nx)).sum(axis=1, keepdims=True) / sxx_safe, 0.0)
    shift = xbar[:, None] - xa
    h = 1.0 / n + np.where(ok, dx * dx / sxx_safe, 0.0)
    c = 1.0 / n + np.where(ok, shift * dx / sxx_safe, 0.0)
    weight = (c / (1.0 - h)) ** 2
    v = 0.0
    for y in (0.0, 1.0):
        e = y - ya - b * dx
        v = v + (counts[:, :, int(y)] * weight * e * e).sum(axis=1)
    return (ya + b * shift)[:, 0], v, b[:, 0]


def _binary_arm(counts, xbar):
    """The score's quantities per replicate (foe.stats.regression_score.binary_arm) from counts
    of shape (replicates, sessions, 2), with x centred at xbar."""
    nx = counts.sum(axis=2).astype(float)
    n = nx.sum(axis=1)
    xc = SESSIONS[None, :] - xbar[:, None]
    xa = (nx * xc).sum(axis=1) / n
    ya = counts[:, :, 1].sum(axis=1) / n
    dx = xc - xa[:, None]
    sxx = (nx * dx * dx).sum(axis=1)
    ok = sxx > 0
    sxx_safe = np.where(ok, sxx, 1.0)
    b = np.where(ok, (dx * counts[:, :, 1]).sum(axis=1) / sxx_safe, 0.0)
    c = 1.0 / n[:, None] - np.where(ok, xa / sxx_safe, 0.0)[:, None] * dx
    return {"nx": nx, "xc": xc, "n": n, "m": ya - b * xa, "b": b,
            "a00": 1.0 / n + np.where(ok, xa * xa / sxx_safe, 0.0),
            "a01": np.where(ok, -xa / sxx_safe, 0.0), "c": c, "xa": xa, "ya": ya}


def _score_z(arm1, arm0, theta, ratio, spread):
    """lin_score_z per replicate: H0 m1 - ratio m0 = theta; spread = sum (x - xbar)^2 / N^2."""
    r = ratio
    d = arm1["m"] - r * arm0["m"] - theta
    lam = d / (arm1["a00"] + r * r * arm0["a00"])
    fits = ((arm1, arm1["m"] - arm1["a00"] * lam, arm1["b"] - arm1["a01"] * lam),
            (arm0, arm0["m"] + r * arm0["a00"] * lam, arm0["b"] + r * arm0["a01"] * lam))
    sums = []
    for arm, m, b in fits:
        # foe.stats.regression_score._moments
        centre = np.clip(m + b * arm["xa"], 0.0, 1.0)
        total, own = centre * (1.0 - centre), arm["ya"] * (1.0 - arm["ya"])
        shrink = np.sqrt(np.where(own > total, total / \
                         np.where(own > 0, own, 1.0), 1.0))
        e = (shrink * b)[:, None] * (arm["xc"] - arm["xa"][:, None])
        u = centre[:, None] + e
        c2 = arm["nx"] * arm["c"] ** 2
        residual = np.maximum(total - (arm["nx"] * e * e).sum(axis=1) / arm["n"], 0.0)
        variance = np.maximum((c2 * u * (1.0 - u)).sum(axis=1),
                              c2.sum(axis=1) * residual)
        u = np.clip(u, 0.0, 1.0)
        third = arm["nx"] * arm["c"] ** 3 * u * (1.0 - u) * (1.0 - 2.0 * u)
        sums.append((variance, third.sum(axis=1)))
    (v1, k1), (v0, k0) = sums
    big_n = arm1["n"] + arm0["n"]
    v = (v1 + r * r * v0) * big_n / (big_n - 1.0) + \
         (fits[0][2] - r * fits[1][2]) ** 2 * spread
    return corrected_score(d, v, k1 - r**3 * k0)


def _fieller(m1, m0, v1, v0, z, cov=0.0):
    """Fieller's set for m1 / m0 (compute_relative_interval): bounds, and whether it is bounded
    and defined. cov is Cov(m1, m0), which the covariate mean's term adds."""
    qa = m0 * m0 - z * z * v0
    bounded = qa > 0
    half_b = m1 * m0 - z * z * cov
    qc = m1 * m1 - z * z * v1
    root = np.sqrt(np.maximum(half_b * half_b - qa * qc, 0.0))
    safe = np.where(bounded, qa, 1.0)
    low = np.where(bounded, (half_b - root) / safe, -np.inf)
    high = np.where(bounded, (half_b + root) / safe, np.inf)
    undefined = (m0 == 0) | ((m1 == 0) & (v1 == 0))
    return low, high, bounded, undefined


def _tally(out, m, v, b, spread, ns, truth_diff, truth_ratio):
    """Add a chunk's rejections and misses to out (HC3 Wald and Fieller, with the covariate
    mean's term); m, v, b and the arm sizes ns hold the control first."""
    k = len(ns) - 1
    z2, z1 = _critical(ns)
    diff = m[1:] - m[0]
    se = np.sqrt(v[1:] + v[0] + (b[1:] - b[0]) ** 2 * spread)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, diff / se, 0.0)  # a zero SE gives p = 1 (run_ztest)
    out["two-sided"] += int((np.abs(z) > z2).any(axis=0).sum())
    out["greater"] += int((z > z1).any(axis=0).sum())
    out["less"] += int((z < -z1).any(axis=0).sum())
    if k != 1:
        return
    out["ci_below"] += int((diff[0] + z2 * se[0] < truth_diff).sum())
    out["ci_above"] += int((diff[0] - z2 * se[0] > truth_diff).sum())
    if truth_ratio is None:
        return
    low, high, bounded, undefined = _fieller(
        m[1], m[0], v[1] + b[1] ** 2 * spread, v[0] + b[0] ** 2 * spread, z2,
        b[1] * b[0] * spread)
    keep = bounded & ~undefined
    out["rel_below"] += int((keep & (high < truth_ratio)).sum())
    out["rel_above"] += int((keep & (low > truth_ratio)).sum())
    out["rel_undefined"] += int(undefined.sum())


def _tally_binary(out, arms, spread, ns, truth_diff, truth_ratio):
    """The same for the corrected score on binary counts: the test is Z(0); a tail misses when
    Z at the truth is beyond the critical value (the interval inverts Z)."""
    k = len(ns) - 1
    z2, z1 = _critical(ns)
    z = np.array([_score_z(arm, arms[0], 0.0, 1.0, spread) for arm in arms[1:]])
    out["two-sided"] += int((np.abs(z) > z2).any(axis=0).sum())
    out["greater"] += int((z > z1).any(axis=0).sum())
    out["less"] += int((z < -z1).any(axis=0).sum())
    if k != 1:
        return
    zt = _score_z(arms[1], arms[0], truth_diff, 1.0, spread)
    out["ci_below"] += int((zt > z2).sum())
    out["ci_above"] += int((zt < -z2).sum())
    undefined = ~(arms[0]["m"] > 0)
    zr = _score_z(arms[1], arms[0], 0.0, truth_ratio, spread)
    out["rel_below"] += int((~undefined & (zr > z2)).sum())
    out["rel_above"] += int((~undefined & (zr < -z2)).sum())
    out["rel_undefined"] += int(undefined.sum())


_RESULTS = {}


def _design(fn):
    """Cache a design's result (all cells on the same draws share it); the module fixture can
    fill the cache from worker processes. fn.compute is the uncached function."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def cached(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = (fn.__name__, tuple(bound.arguments.values()))
        if key not in _RESULTS:
            _RESULTS[key] = fn(*bound.args)
        return _RESULTS[key]

    cached.compute = fn
    return cached


def _empty():
    keys = ALTERNATIVES + ("ci_below", "ci_above", "rel_below",
                           "rel_above", "rel_undefined")
    return dict.fromkeys(keys, 0)


@functools.lru_cache(maxsize=None)
def _sessions_pmf():
    pmf = poisson.pmf(SESSIONS, SESSIONS_MEAN)
    pmf[-1] += poisson.sf(SESSIONS_MAX, SESSIONS_MEAN)
    return pmf


def _conversion(p, lift):
    return np.clip(p * (1 + lift) * (1 + SESSIONS) / 3.0, 0.0, 1.0)


def _cell_probs(p, lift):
    """Probabilities of the (sessions, converted) pairs, flattened sessions-major."""
    pmf, q = _sessions_pmf(), _conversion(p, lift)
    return np.column_stack([pmf * (1 - q), pmf * q]).ravel()


def _binary_truth(p, lift):
    pmf = _sessions_pmf()
    mu0, mu1 = (pmf * _conversion(p, 0.0)).sum(), (pmf * _conversion(p, lift)).sum()
    return mu1 - mu0, mu1 / mu0


@_design
def _binary(p, n0, ratio, k, lift):
    """Rejection and miss rates on binary outcomes."""
    seed = seed_for(cell_id(ENGINE, "draws", outcome="binary", base_rate=p, control_n=n0,
                            ratio=ratio, challengers=k, lift=lift))
    rng = np.random.default_rng(seed)
    ns = [n0] + [round(n0 * ratio)] * k
    probs = [_cell_probs(p, 0.0)] + [_cell_probs(p, lift)] * k
    truth_diff, truth_ratio = _binary_truth(p, lift)
    out = _empty()
    chunk = 5_000
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        counts = [rng.multinomial(n, q, size=r).reshape(r, SESSIONS_MAX + 1, 2)
                  for n, q in zip(ns, probs)]
        xbar = sum((c.sum(axis=2) * SESSIONS).sum(axis=1) for c in counts) / sum(ns)
        spread = sum((c.sum(axis=2) * (SESSIONS - xbar[:, None]) ** 2).sum(axis=1)
                     for c in counts) / sum(ns) ** 2
        arms = [_binary_arm(c, xbar) for c in counts]
        _tally_binary(out, arms, spread, ns, truth_diff, truth_ratio)
    return {key: val / REPS for key, val in out.items()}, seed


def _draw_rows(rng, family, shape, size, lift, challenger):
    """Covariate and outcome rows. normal: shape is the challengers' slope shift; lognormal:
    the shape sigma."""
    z1, z2 = rng.standard_normal(size), rng.standard_normal(size)
    if family == "normal":
        slope = RHO + (shape if challenger else 0.0)
        return z1, slope * z1 + math.sqrt(1 - RHO ** 2) * z2 + lift
    s = shape
    x = np.exp(s * z1 - s * s / 2)
    y = np.exp(s * (RHO * z1 + math.sqrt(1 - RHO ** 2) * z2) - s * s / 2) * (1 + lift)
    return x, y


@_design
def _rows(family, shape, n0, ratio, k, lift):
    """Rejection and miss rates on normal or lognormal rows."""
    seed = seed_for(cell_id(ENGINE, "draws", outcome=family, shape=shape, control_n=n0,
                            ratio=ratio, challengers=k, lift=lift))
    rng = np.random.default_rng(seed)
    ns = [n0] + [round(n0 * ratio)] * k
    if family == "normal":
        truth_diff, truth_ratio = lift, None
    else:
        truth_diff, truth_ratio = lift, 1 + lift
    out = _empty()
    chunk = max(1, ROWS_PER_CHUNK // sum(ns))
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        arms = [_draw_rows(rng, family, shape, (r, n), lift if j else 0.0, j > 0)
                for j, n in enumerate(ns)]
        xbar = sum(x.sum(axis=1) for x, _ in arms) / sum(ns)
        spread = sum(((x - xbar[:, None]) ** 2).sum(axis=1)
                     for x, _ in arms) / sum(ns) ** 2
        stats = [_arm_from_rows(x, y, xbar) for x, y in arms]
        m, v, b = (np.array([s[i] for s in stats]) for i in range(3))
        _tally(out, m, v, b, spread, ns, truth_diff, truth_ratio)
    return {key: val / REPS for key, val in out.items()}, seed


def _rates(outcome, shape, n0, ratio, k, lift):
    if outcome == "binary":
        return _binary(shape, n0, ratio, k, lift)
    return _rows(outcome, shape, n0, ratio, k, lift)


# --------------------------------------------------------------------------------------------
# Lin's adjustment: cells
# --------------------------------------------------------------------------------------------


def _record(calibration_report, engine, claim, kind, nominal, estimate, seed, **grid):
    cid = cell_id(engine, claim, **grid)
    row = evaluate(engine, claim, kind, nominal, estimate, REPS, seed, cid)
    calibration_report.append(row)
    if kind != REFERENCE:
        assert row.passed, row.message()


def _params(names, cells):
    return pytest.mark.parametrize(
        names, [pytest.param(*c, marks=_marks(c)) for c in cells]
    )


def _null_designs():
    """(outcome, shape, control rows, ratio, challengers): three challengers at every split for
    binary outcomes, at 1 : 1 for rows."""
    designs = [("binary", p, n0, r, k) for p, n0, r, k in
               itertools.product(BASE_RATES, BINARY_N, RATIOS, CHALLENGERS)]
    for family, shapes in (("normal", (0.0,)), ("lognormal", SIGMAS)):
        designs += [(family, s, n0, r, k) for s, n0, r, k in
                    itertools.product(shapes, ROW_N, RATIOS, CHALLENGERS)
                    if k == 1 or r == 1.0]
    return designs


def _lift_designs():
    """(outcome, shape, control rows, ratio, lift), one challenger."""
    designs = [("binary", p, n0, r, lift) for p, n0, r, lift in
               itertools.product(BASE_RATES, BINARY_N, RATIOS, LIFTS)]
    designs += [("lognormal", s, n0, r, lift) for s, n0, r, lift in
                itertools.product(SIGMAS, ROW_N, RATIOS, LIFTS)]
    return designs


SLOPE_DESIGNS = list(itertools.product(SLOPE_SHIFTS, ROW_N, RATIOS))

FP_CELLS = [("fp", *d, alt) for d in _null_designs() for alt in ALTERNATIVES]
TAIL_CELLS = [("tail", *d, interval, tail) for d in _lift_designs()
              for interval in ("ci", "ci_relative") for tail in TAILS]
SLOPE_CELLS = [("slopes", *d, tail) for d in SLOPE_DESIGNS for tail in TAILS]


@_params("cell,outcome,shape,n0,ratio,k,alternative", FP_CELLS)
def test_false_positives(calibration_report, cell, outcome, shape, n0, ratio, k, alternative):
    rates, seed = _rates(outcome, shape, n0, ratio, k, 0.0)
    _record(calibration_report, ENGINE, "false_positive_rate", AT_MOST, ALPHA,
            rates[alternative], seed, outcome=outcome, shape=shape, control_n=n0, ratio=ratio,
            challengers=k, alternative=alternative)


@_params("cell,outcome,shape,n0,ratio,lift,interval,tail", TAIL_CELLS)
def test_interval_tails(calibration_report, cell, outcome, shape, n0, ratio, lift, interval, tail):
    rates, seed = _rates(outcome, shape, n0, ratio, 1, lift)
    key = ("ci_" if interval == "ci" else "rel_") + tail
    _record(calibration_report, ENGINE, f"{interval}_tail", AT_MOST, ALPHA / 2, rates[key],
            seed, outcome=outcome, shape=shape, control_n=n0, ratio=ratio, lift=lift,
            tail=tail)


@pytest.mark.parametrize("outcome,shape,n0,ratio,lift", [
    d for d in _lift_designs() if d[0] == "binary" and d[1] == 0.01 and d[2] == 200
])
def test_relative_undefined(calibration_report, outcome, shape, n0, ratio, lift):
    """How often ci_relative is None (no conversions in the control at the covariate mean, or
    none in the challenger): a reference row."""
    rates, seed = _rates(outcome, shape, n0, ratio, 1, lift)
    _record(calibration_report, ENGINE, "ci_relative_undefined", REFERENCE, 0.0,
            rates["rel_undefined"], seed, outcome=outcome, shape=shape, control_n=n0,
            ratio=ratio, lift=lift)


@_params("cell,shift,n0,ratio,tail", SLOPE_CELLS)
def test_heterogeneous_slopes(calibration_report, cell, shift, n0, ratio, tail):
    """Equal means, different slopes: ci's tails against the effect in the population, 0."""
    rates, seed = _rates("normal", shift, n0, ratio, 1, 0.0)
    _record(calibration_report, ENGINE, "ci_tail_heterogeneous_slopes", AT_MOST, ALPHA / 2,
            rates["ci_" + tail], seed, slope_shift=shift, control_n=n0, ratio=ratio, tail=tail)


# --------------------------------------------------------------------------------------------
# Reduction factor phi
# --------------------------------------------------------------------------------------------

PHI_RATE = 0.03
PHI_DAYS = (14, 28, 56)
PHI_TRAFFIC = ("flat", "spiky")
PHI_WEEKDAYS = (False, True)
FIRST_DAY = "2026-01-05"  # a Monday: day d is weekday d % 7

SHOCKS = (0.0, 0.2)  # log-scale SD of a daily rate shock shared by both arms
SHOCK_RATIOS = (0.25, 1.0)
DAILY_CONTROL = 1_000
EXPERIMENT_DAYS = 14
HISTORY_DAYS = 28
PHI_UPPER = 5.0  # calculate_aggregate_variance_factor's default phi_upper

CUPED_RHOS = (0.3, 0.5, 0.7)
CUPED_RATE = 0.05
CUPED_VISITORS = 2_000  # per arm


def _traffic(kind, days):
    d = np.arange(days)
    if kind == "flat":
        return (1_000 + np.round(200 * np.sin(2 * np.pi * d / 7))).astype(int)
    # one day in ten at 20 times the traffic
    return np.where(d % 10 == 3, 20_000, 1_000)


def _raw_phi(c, v, weekdays):
    """calculate_aggregate_variance_factor's raw phi on arrays: conversions c (replicates,
    days), visitors v (days,)."""
    n = len(v)
    rates = c / v
    w = v / v.sum()
    if weekdays:
        day = np.arange(n) % 7
        expected = np.empty_like(rates)
        for g in np.unique(day):
            idx = day == g
            expected[:, idx] = (c[:, idx].sum(axis=1) / v[idx].sum())[:, None]
        k = len(np.unique(day))
    else:
        expected = (rates * w).sum(axis=1, keepdims=True)
        k = 1
    observed = (w * (rates - expected) ** 2).sum(axis=1)
    if n - k > 0:
        observed = observed * n / (n - k)
    binomial = (w * rates * (1 - rates) / v).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(binomial > 0, observed / binomial, 1.0)


def _history_frame(c, v):
    return pd.DataFrame({"visitors": v, "conversions": c,
                         "date": pd.date_range(FIRST_DAY, periods=len(v))})


@_design
def _phi_null(days, traffic, weekdays):
    seed = seed_for(cell_id(PHI_ENGINE, "draws", days=days,
                    traffic=traffic, weekdays=weekdays))
    rng = np.random.default_rng(seed)
    v = _traffic(traffic, days)
    c = rng.binomial(v, PHI_RATE, size=(REPS, days))
    phi = _raw_phi(c, v, weekdays)
    for i in range(3):  # the arrays against the engine
        res = calculate_aggregate_variance_factor(
            _history_frame(c[i], v), date_col="date" if weekdays else None)
        assert math.isclose(phi[i], res["phi"], rel_tol=1e-9), (i, phi[i], res["phi"])
    return float(phi.mean()), float(phi.std(ddof=1)), seed


@pytest.mark.parametrize("days,traffic,weekdays",
                         list(itertools.product(PHI_DAYS, PHI_TRAFFIC, PHI_WEEKDAYS)))
def test_phi_mean_on_binomial_history(calibration_report, days, traffic, weekdays):
    mean, sd, seed = _phi_null(days, traffic, weekdays)
    cid = cell_id(PHI_ENGINE, "mean_raw_phi", days=days,
                  traffic=traffic, weekdays=weekdays)
    row = evaluate(PHI_ENGINE, "mean_raw_phi", EXACTLY, 1.0, mean, REPS, seed, cid,
                   se=sd / math.sqrt(REPS))
    calibration_report.append(row)
    assert row.passed, row.message()


def _p_values(z, alternative):
    if alternative == "two-sided":
        return np.minimum(1.0, 2 * norm.sf(np.abs(z)))
    return norm.sf(z) if alternative == "greater" else norm.cdf(z)


@_design
def _shared_shock(shock, ratio):
    """run_synthesis with phi from a history of the same process: every day's rate has a shock
    shared by both arms (and by the history's traffic)."""
    seed = seed_for(cell_id(PHI_ENGINE, "draws", shock=shock, ratio=ratio))
    rng = np.random.default_rng(seed)
    n1_day = round(DAILY_CONTROL * ratio)
    history_v = np.full(HISTORY_DAYS, DAILY_CONTROL + n1_day)

    def rates(days):
        return PHI_RATE * np.exp(shock * rng.standard_normal((REPS, days)) - shock ** 2 / 2)

    history = rng.binomial(history_v, rates(HISTORY_DAYS))
    phi = np.clip(_raw_phi(history, history_v, False), 1.0, PHI_UPPER)
    day_rates = rates(EXPERIMENT_DAYS)
    x0 = rng.binomial(DAILY_CONTROL, day_rates).sum(axis=1)
    x1 = rng.binomial(n1_day, day_rates).sum(axis=1)
    n0, n1 = DAILY_CONTROL * EXPERIMENT_DAYS, n1_day * EXPERIMENT_DAYS
    z = two_sample_score_z(x1, n1, x0, n0, phi)
    out = {alt: float((_p_values(z, alt) < ALPHA).mean()) for alt in ALTERNATIVES}
    for i in range(3):  # phi and the p-value against the engine
        res = calculate_aggregate_variance_factor(_history_frame(history[i], history_v))
        assert math.isclose(phi[i], res["reduction_factor"], rel_tol=1e-9), i
        for alt in ALTERNATIVES:
            r = run_synthesis(ExperimentInput(
                visitors=[n0, n1], conversions=[int(x0[i]), int(x1[i])],
                reduction_factor=float(phi[i]), alternative=AlternativeHypothesis(alt)))[0]
            assert math.isclose(_p_values(z[i], alt),
                                r.p_value, rel_tol=1e-9, abs_tol=1e-15)
    out["mean_phi"] = float(phi.mean())
    return out, seed


@pytest.mark.parametrize("shock,ratio,alternative",
                         list(itertools.product(SHOCKS, SHOCK_RATIOS, ALTERNATIVES)))
def test_applied_phi_keeps_alpha(calibration_report, shock, ratio, alternative):
    rates, seed = _shared_shock(shock, ratio)
    _record(calibration_report, PHI_ENGINE, "false_positive_rate_applied_phi", AT_MOST, ALPHA,
            rates[alternative], seed, shock=shock, ratio=ratio, alternative=alternative)


def _support(n, p, truncation=1e-13):
    lo, hi = (int(v) for v in binom.ppf([truncation, 1 - truncation], n, p))
    x = np.arange(max(lo - 1, 0), min(hi + 1, n) + 1)
    return x, binom.pmf(x, n, p)


@pytest.mark.parametrize("rho", CUPED_RHOS)
def test_cuped_ratio_as_phi(calibration_report, rho):
    """Reference rows: run_synthesis on unadjusted counts with phi = 1 - rho^2 (a CUPED variance
    ratio), two-sided, computed exactly. The variance of the tested difference is not reduced,
    so the rate exceeds alpha (section 9.3)."""
    phi = 1 - rho ** 2
    x, w = _support(CUPED_VISITORS, CUPED_RATE)
    X0, X1 = np.meshgrid(x, x, indexing="ij")
    z = two_sample_score_z(X1, CUPED_VISITORS, X0, CUPED_VISITORS, phi)
    rate = float((np.outer(w, w) * (_p_values(z, "two-sided") < ALPHA)).sum())
    i, j = len(x) // 2, len(x) // 2 + 3
    r = run_synthesis(ExperimentInput(visitors=[CUPED_VISITORS] * 2,
                                      conversions=[int(x[i]), int(x[j])],
                                      reduction_factor=phi))[0]
    assert math.isclose(_p_values(z[i, j], "two-sided"), r.p_value, rel_tol=1e-9)
    cid = cell_id(PHI_ENGINE, "false_positive_rate_cuped_ratio", rho=rho, base_rate=CUPED_RATE,
                  visitors=CUPED_VISITORS)
    calibration_report.append(evaluate_exact(
        PHI_ENGINE, "false_positive_rate_cuped_ratio", REFERENCE, ALPHA, rate, cid))


# --------------------------------------------------------------------------------------------
# Designs in parallel, and the arrays against the engine
# --------------------------------------------------------------------------------------------


def _designs():
    """Every design the cells above draw, as (function name, arguments), the largest first."""
    jobs = []
    for outcome, shape, n0, ratio, k in _null_designs():
        jobs.append(("_binary", (shape, n0, ratio, k, 0.0)) if outcome == "binary"
                    else ("_rows", (outcome, shape, n0, ratio, k, 0.0)))
    for outcome, shape, n0, ratio, lift in _lift_designs():
        jobs.append(("_binary", (shape, n0, ratio, 1, lift)) if outcome == "binary"
                    else ("_rows", (outcome, shape, n0, ratio, 1, lift)))
    jobs += [("_rows", ("normal", s, n0, r, 1, 0.0)) for s, n0, r in SLOPE_DESIGNS]
    jobs += [("_phi_null", d)
              for d in itertools.product(PHI_DAYS, PHI_TRAFFIC, PHI_WEEKDAYS)]
    jobs += [("_shared_shock", d) for d in itertools.product(SHOCKS, SHOCK_RATIOS)]
    jobs = list(dict.fromkeys(jobs))

    def size(job):
        name, a = job
        if name == "_rows":
            return a[2] * (1 + a[3] * a[4])
        return 1.0

    return sorted(jobs, key=size, reverse=True)


def _compute(name, args):
    return globals()[name].compute(*args)


def _key_args(name, args):
    bound = inspect.signature(globals()[name].compute).bind(*args)
    bound.apply_defaults()
    return tuple(bound.arguments.values())


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first. The lone
    cells of a narrow selection (-k) compute their designs as they come."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [j for j in _designs() if (j[0], _key_args(*j)) not in _RESULTS]
    if WORKERS > 1 and selected > len(jobs):
        with ProcessPoolExecutor(WORKERS) as pool:
            for job, result in zip(jobs, pool.map(_compute, *zip(*jobs))):
                _RESULTS[(job[0], _key_args(*job))] = result
    yield


def _close(a, b):
    if math.isinf(b) or math.isinf(a):
        return a == b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _check_against_engine(arms, k, alternative, counts=None):
    """arms: [(x, y)] one data set, control first; counts: the same as (sessions, converted)
    counts for binary outcomes, which the engine tests with the corrected score. Compare every
    challenger's row."""
    xbar = np.array([sum(x.sum() for x, _ in arms) / sum(len(x) for x, _ in arms)])
    big_n = sum(len(x) for x, _ in arms)
    spread = sum(((x - xbar[0]) ** 2).sum() for x, _ in arms) / big_n**2
    stats = [_arm_from_rows(x[None, :], y[None, :], xbar) for x, y in arms]
    labels = ["a_control"] + [f"challenger_{j}" for j in range(1, k + 1)]
    df = pd.DataFrame({
        "variant": np.concatenate([[lab] * len(x) for lab, (x, _) in zip(labels, arms)]),
        "pre": np.concatenate([x for x, _ in arms]),
        "outcome": np.concatenate([y for _, y in arms]),
    })
    rows = run_lin_adjustment(df, "outcome", "pre", control_label="a_control",
                              alternative=AlternativeHypothesis(alternative))
    a = _alpha([len(x) for x, _ in arms], alternative)
    zc = norm.ppf(1 - a / 2) if alternative == "two-sided" else norm.ppf(1 - a)
    m0, v0, b0 = (t[0] for t in stats[0])
    scores = [_binary_arm(c, xbar) for c in counts] if counts is not None else None
    for j, row in enumerate(rows, start=1):
        m1, v1, b1 = (t[0] for t in stats[j])
        diff = m1 - m0
        se = math.sqrt(v1 + v0 + (b1 - b0) ** 2 * spread)
        assert _close(diff, row.absolute_lift) and _close(
            se, row.std_err), (j, diff, row)
        assert math.isclose(row.alpha, a, rel_tol=1e-12)
        if scores is not None:
            def z_at(theta=0.0, ratio=1.0):
                return float(_score_z(scores[j], scores[0], theta, ratio, spread)[0])

            p = float(_p_values(np.array(z_at()), alternative))
            assert math.isclose(p, row.p_value, rel_tol=1e-9,
                                abs_tol=1e-15), (j, p, row)
            ends = [(row.ci[0], zc), (row.ci[1], -zc)]
            rel = [(row.ci_relative[0], zc), (row.ci_relative[1], -zc)]
            for (limit, target), (r_limit, r_target) in zip(ends, rel):
                if math.isfinite(limit) and abs(limit) < 1:
                    assert math.isclose(z_at(theta=limit), target,
                                        abs_tol=1e-7), (j, row)
                if math.isfinite(r_limit) and r_limit > -1:
                    assert math.isclose(z_at(ratio=1 + r_limit), r_target, abs_tol=1e-7)
            assert row.ci_relative_method == "scas"
            continue
        z = diff / se
        p = float(_p_values(np.array(z), alternative))
        assert math.isclose(p, row.p_value, rel_tol=1e-9,
                            abs_tol=1e-15), (j, p, row.p_value)
        if alternative == "two-sided":
            assert _close(diff - zc * se, row.ci[0]
                          ) and _close(diff + zc * se, row.ci[1])
        low, high, bounded, undefined = (
            float(t) for t in _fieller(np.array(m1), np.array(m0),
                                       np.array(v1 + b1**2 * spread),
                                       np.array(v0 + b0**2 * spread), zc, b1 * b0 * spread))
        if undefined:
            assert row.ci_relative is None
        elif alternative == "two-sided":
            assert _close(low - 1, row.ci_relative[0]
                          ) and _close(high - 1, row.ci_relative[1])


def _counts_to_rows(counts):
    """One data set's (sessions, converted) counts as rows."""
    x = np.repeat(np.tile(SESSIONS, 2), np.concatenate([counts[:, 0], counts[:, 1]]))
    y = np.repeat(np.repeat([0.0, 1.0], len(SESSIONS)),
                  np.concatenate([counts[:, 0], counts[:, 1]]))
    return x, y


@pytest.mark.parametrize("outcome,shape", [("binary", 0.05), ("binary", 0.2), ("normal", 0.7),
                                           ("lognormal", 1.5)])
def test_arrays_match_the_engine(outcome, shape):
    """The array formulas against run_lin_adjustment on data sets of every outcome, with 1 and 3
    challengers and every alternative; binary counts also against the per-row formulas."""
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "check", outcome=outcome,
                                                 shape=shape)))
    for (n0, n1, k), alternative in itertools.product(
            ((300, 75, 1), (120, 480, 1), (200, 200, 3)), ALTERNATIVES):
        if outcome == "binary":
            arms, counts = [], []
            for j, n in enumerate([n0] + [n1] * k):
                c = rng.multinomial(n, _cell_probs(shape, 0.3 if j else 0.0))
                c = c.reshape(SESSIONS_MAX + 1, 2)
                counts.append(c[None])
                arms.append(_counts_to_rows(c))
            xbar = np.array([sum(x.sum() for x, _ in arms) / sum(len(x)
                            for x, _ in arms)])
            for c, (x, y) in zip(counts, arms):
                mc, vc, bc = _arm_from_counts(c, xbar)
                mr, vr, br = _arm_from_rows(x[None, :], y[None, :], xbar)
                assert _close(mc[0], mr[0]) and _close(
                    vc[0], vr[0]) and _close(bc[0], br[0])
            _check_against_engine(arms, k, alternative, counts)
        else:
            arms = [_draw_rows(rng, outcome, shape, n, 0.3 if j else 0.0, j > 0)
                    for j, n in enumerate([n0] + [n1] * k)]
            _check_against_engine(arms, k, alternative)
