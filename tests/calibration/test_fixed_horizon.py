"""
Calibration cells of the fixed-horizon frequentist test (`run_synthesis`), roadmap C1.3.

A fixed-horizon test on two binomial counts can be computed exactly: every pair of counts is
enumerated with its probability (binomial mass below 1e-13 per arm is dropped). The cells hold
the exact rates to the band of a 20,000-replicate Monte Carlo cell (_cells.evaluate_exact).

- False-positive rate under the null, at most alpha, family-wise over K challengers that share
  the control (Dunnett, roadmap C2.1). Given the control count the challengers are independent, so the
  family-wise rate is exact too.
- `ci_diff` and `ci_relative` at a true lift: each finite tail misses the truth at most alpha/2
  (two-sided) or alpha (one-sided). An unbounded relative interval covers; an undefined one
  (`None`) is left out and its rate recorded as a reference row.
- The C1.5 relative-lift checks, moved here with their claims unchanged.

The engine's test is the skewness-corrected score of Laud (2017) and its intervals invert it
(roadmap C1.10; docs/dev/derivations/fixed-horizon-score.md). The cells reproduce it on arrays
(`_engine_arrays`): the p-value from the score at the null, and an interval's miss from the score
at the true value (Z decreases in theta, so the upper limit is below the truth exactly when
Z(truth) < -z, and the lower limit above it when Z(truth) > z), with no root search. Every
design checks the reproduction against `run_synthesis` at sampled outcomes.

Cells listed in SPARSE fail: with about two expected conversions in the smaller arm the counts
move one at a time and the rate swings around alpha (sparse_conversions). Exact values do not
depend on the NumPy version, so these expected failures are strict.

Design: docs/dev/design/calibration-gate.md.
"""

import functools
import itertools
import math

import numpy as np
import pytest
from scipy.stats import binom, norm

from _cells import (
    AT_MOST, EXACTLY, REFERENCE, cell_id, evaluate, evaluate_exact, seed_for,
)
from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist import compute_relative_interval
from foe.frequentist.engine import run_synthesis
from foe.frequentist.inference import apply_dunnett

pytestmark = pytest.mark.calibration

ENGINE = "frequentist"
ALPHA = 0.05
TRUNCATION = 1e-13

BASE_RATES = (0.01, 0.05, 0.20)
CONTROL_N = (200, 1_000, 5_000, 20_000)
RATIOS = (0.25, 1.0, 4.0)  # challenger visitors per control visitor
ALTERNATIVES = ("two-sided", "greater", "less")
CHALLENGERS = (1, 3)
LIFTS = (0.1, 0.3)  # true relative lift for the interval cells

NULL_GRID = list(itertools.product(BASE_RATES, CONTROL_N,
                 RATIOS, ALTERNATIVES, CHALLENGERS))
INTERVAL_GRID = list(itertools.product(
    BASE_RATES, CONTROL_N, RATIOS, LIFTS, ALTERNATIVES))

# Exact rates over the band (deterministic, so strict): designs with about two expected
# conversions in the smaller arm, where nearly every outcome carries sparse_conversions.
SPARSE = {
    (0.01, 1000, 0.25, 'less', 1),  # 5.70%
    (0.05, 200, 0.25, 'less', 1),  # 5.67%
}
SPARSE_INTERVALS = {
    (0.01, 200, 1.0, 0.1, 'greater', 'ci_diff', 'above'),  # 5.77%, two expected an arm
    (0.01, 1000, 0.25, 0.1, 'less', 'ci_diff', 'below'),  # 5.76%
}


def _tails(alternative):
    """The finite tails of an interval and the nominal miss rate of each."""
    if alternative == "two-sided":
        return (("below", ALPHA / 2), ("above", ALPHA / 2))
    # GREATER reports (low, inf): it misses when the truth is below low, i.e. low is above it.
    return (("above", ALPHA),) if alternative == "greater" else (("below", ALPHA),)


def _support(n, p):
    lo, hi = (int(v) for v in binom.ppf([TRUNCATION, 1 - TRUNCATION], n, p))
    x = np.arange(max(lo - 1, 0), min(hi + 1, n) + 1)
    return x, binom.pmf(x, n, p)


@functools.lru_cache(maxsize=None)
def _lattice(p0, lift, n0, n1):
    """Control and challenger counts and their probabilities."""
    x0, w0 = _support(n0, p0)
    x1, w1 = _support(n1, p0 * (1 + lift))
    return x0, w0, x1, w1


def _fieller(x0, n0, x1, n1, zc):
    """Fieller's set for p1 / p0 minus 1 with the Wald arm variances (compute_relative_interval,
    no covariance): the C1.5 checks, which stay with that function (Lin's adjustment uses it)."""
    p0, p1 = x0 / n0, x1 / n1
    v0, v1 = p0 * (1 - p0) / n0, p1 * (1 - p1) / n1
    qa = p0 * p0 - zc * zc * v0
    half_b = p1 * p0
    qc = p1 * p1 - zc * zc * v1
    bounded = qa > 0
    root = np.sqrt(np.maximum(half_b * half_b - qa * qc, 0.0))
    safe = np.where(bounded, qa, 1.0)
    rlo = np.where(bounded, (half_b - root) / safe - 1, -np.inf)
    rhi = np.where(bounded, (half_b + root) / safe - 1, np.inf)
    undefined = (x0 == 0) | ((x1 == 0) & (v1 == 0))
    return rlo, rhi, undefined


def _corrected(s, v, mu3):
    """Laud (2017) eq. (3) solved as in Appendix A.5, on arrays; V = 0 gives 0."""
    ok = v > 0
    v = np.where(ok, v, 1.0)
    a = np.where(ok, mu3, 0.0) / (6 * v)
    b = np.sqrt(v)
    c = -(np.where(ok, s, 0.0) + a)
    disc = b * b - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(disc >= 0, -2 * c / \
                     (b + np.sqrt(np.maximum(disc, 0.0))), -b / (2 * a))
    return np.where(ok & np.isfinite(z), z, 0.0)


def _third(p, n):
    return p * (1 - p) * (1 - 2 * p) / (n * n)


def _z_difference(x0, n0, x1, n1, theta):
    """Score for p1 - p0 = theta (challenger first): Laud (2017), Appendix A.1, the cubic's
    closed form for the restricted control rate."""
    N, X = n0 + n1, x0 + x1
    B = (n1 + 2 * n0) * theta - N - X
    C = (n0 * theta - N - 2 * x0) * theta + X
    D = x0 * theta * (1 - theta)
    v = B ** 3 / (3 * N) ** 3 - B * C / (6 * N * N) + D / (2 * N)
    u = np.sign(v) * np.sqrt(np.maximum(B * B / (3 * N) ** 2 - C / (3 * N), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        cosarg = np.clip(np.where(u != 0, v / u ** 3, 0.0), -1.0, 1.0)
    w = (np.pi + np.arccos(cosarg)) / 3
    q0 = np.clip(np.where(u == 0, -B / (3 * N), 2 * \
                 u * np.cos(w) - B / (3 * N)), 0.0, 1.0)
    q1 = np.clip(q0 + theta, 0.0, 1.0)
    var = (q1 * (1 - q1) / n1 + q0 * (1 - q0) / n0) * N / (N - 1)
    return _corrected(x1 / n1 - x0 / n0 - theta, var, _third(q1, n1) - _third(q0, n0))


def _z_ratio(x0, n0, x1, n1, theta):
    """Score for p1 / p0 = theta (challenger first): Laud (2017), Appendix A.2."""
    N, X = n0 + n1, x0 + x1
    B = -(n1 * theta + x1 + n0 + x0 * theta)
    q0 = np.clip(
        2 * X / (-B + np.sqrt(np.maximum(B * B - 4 * N * theta * X, 0.0))), 0.0, 1.0)
    q1 = np.clip(q0 * theta, 0.0, 1.0)
    var = (q1 * (1 - q1) / n1 + theta ** 2 * q0 * (1 - q0) / n0) * N / (N - 1)
    mu3 = _third(q1, n1) - theta ** 3 * _third(q0, n0)
    return _corrected(x1 / n1 - theta * x0 / n0, var, mu3)


def _replica(x0, n0, x1, n1, alpha, alternative, truth_diff, truth_ratio):
    """run_synthesis (reduction factor 1) on arrays: the p-value, and for each interval whether
    its upper limit is below the truth ('below') or its lower limit above it ('above')."""
    z0 = _z_difference(x0, n0, x1, n1, 0.0)
    if alternative == "two-sided":
        pval, zc = np.minimum(1.0, 2 * norm.sf(np.abs(z0))), norm.ppf(1 - alpha / 2)
    else:
        pval = norm.sf(z0) if alternative == "greater" else norm.cdf(z0)
        zc = norm.ppf(1 - alpha)
    zd = _z_difference(x0, n0, x1, n1, truth_diff)
    zr = _z_ratio(x0, n0, x1, n1, truth_ratio)
    out = dict(pval=pval, undefined=x0 == 0,
               diff_below=zd < -zc, diff_above=zd > zc, rel_below=zr < -zc, rel_above=zr > zc)
    if alternative == "greater":
        out["diff_below"] = out["rel_below"] = np.zeros_like(zd, dtype=bool)
    elif alternative == "less":
        out["diff_above"] = out["rel_above"] = np.zeros_like(zd, dtype=bool)
    return out


def _engine_result(x0, n0, x1, n1, k, alpha_level, alternative):
    """The first challenger's result from run_synthesis, with k challengers of n1 visitors."""
    data = ExperimentInput(
        visitors=[n0] + [n1] * k, conversions=[int(x0)] + [int(x1)] * k,
        confidence_level=1 - alpha_level, alternative=AlternativeHypothesis(alternative),
    )
    return run_synthesis(data)[0]


def _same(a, b):
    if a is None or b is None:
        return a is b
    return all(
        (x == y) if math.isinf(y) else math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
        for x, y in zip(a, b)
    )


@functools.lru_cache(maxsize=None)
def _engine_arrays(p0, lift, n0, n1, alternative, k):
    """The engine's outputs on the whole lattice, checked against run_synthesis."""
    x0, _, x1, _ = _lattice(p0, lift, n0, n1)
    X0, X1 = (a.astype(float) for a in np.meshgrid(x0, x1, indexing="ij"))
    alpha = apply_dunnett(ALPHA, [n0] + [n1] * k, AlternativeHypothesis(alternative))
    truth_diff, truth_ratio = p0 * lift, 1 + lift
    out = _replica(X0, n0, X1, n1, alpha, alternative, truth_diff, truth_ratio)
    # The reproduction must match the engine: sampled outcomes, the most likely one, and the
    # corners (zero counts).
    check_id = f"{ENGINE}/check/{p0},{lift},{n0},{n1},{alternative},{k}"
    rng = np.random.default_rng(seed_for(check_id))
    picks = list(
        zip(rng.integers(0, X0.shape[0], 12), rng.integers(0, X0.shape[1], 12)))
    picks += [(X0.shape[0] // 2, X0.shape[1] // 2), (0, 0), (0, X0.shape[1] - 1),
              (X0.shape[0] - 1, 0)]
    for i, j in picks:
        r = _engine_result(X0[i, j], n0, X1[i, j], n1, k, ALPHA, alternative)
        assert math.isclose(out["pval"][i, j], r.p_value,
                            rel_tol=1e-9, abs_tol=1e-15), (i, j)
        low, high = r.ci_diff
        assert out["diff_below"][i, j] == (high < truth_diff), (i, j)
        assert out["diff_above"][i, j] == (low > truth_diff), (i, j)
        assert out["undefined"][i, j] == (r.ci_relative is None), (i, j)
        if r.ci_relative is not None:
            low, high = r.ci_relative
            assert out["rel_below"][i, j] == (high < lift), (i, j)
            assert out["rel_above"][i, j] == (low > lift), (i, j)
    out["reject"] = out["pval"] < alpha
    return out


SPARSE_REASON = (
    "about two expected conversions in the smaller arm (sparse_conversions; "
    "docs/dev/derivations/fixed-horizon-score.md section 4)"
)


def _marks(cell, sparse):
    if cell in sparse:
        return pytest.mark.xfail(reason=SPARSE_REASON, strict=True)
    return ()


@pytest.mark.parametrize(
    "p0,n0,ratio,alternative,k",
    [pytest.param(*c, marks=_marks(c, SPARSE)) for c in NULL_GRID],
)
def test_false_positives(calibration_report, p0, n0, ratio, alternative, k):
    n1 = int(n0 * ratio)
    _, w0, _, w1 = _lattice(p0, 0.0, n0, n1)
    reject = _engine_arrays(p0, 0.0, n0, n1, alternative, k)["reject"]
    per_control = reject @ w1  # P(a challenger rejects | control count)
    rate = float(w0 @ (1 - (1 - per_control) ** k))
    cid = cell_id(ENGINE, "false_positive_rate", p0=p0, n_control=n0, ratio=ratio,
                  alternative=alternative, k=k)
    row = evaluate_exact(ENGINE, "false_positive_rate", AT_MOST, ALPHA, rate, cid)
    calibration_report.append(row)
    assert row.passed, row.message()


def _interval_params():
    for p0, n0, ratio, lift, alternative in INTERVAL_GRID:
        for interval in ("ci_diff", "ci_relative"):
            for tail, nominal in _tails(alternative):
                cell = (p0, n0, ratio, lift, alternative, interval, tail)
                marks = _marks(cell, SPARSE_INTERVALS)
                yield pytest.param(*cell, nominal, marks=marks)


@pytest.mark.parametrize(
    "p0,n0,ratio,lift,alternative,interval,tail,nominal", list(_interval_params())
)
def test_interval_tails(
    calibration_report, p0, n0, ratio, lift, alternative, interval, tail, nominal
):
    n1 = int(n0 * ratio)
    _, w0, _, w1 = _lattice(p0, lift, n0, n1)
    w = np.outer(w0, w1)
    out = _engine_arrays(p0, lift, n0, n1, alternative, 1)
    if interval == "ci_diff":
        missed = out[f"diff_{tail}"]
    else:
        missed = ~out["undefined"] & out[f"rel_{tail}"]
    rate = float(w[missed].sum())
    claim = f"{interval}_miss_{tail}"
    cid = cell_id(ENGINE, claim, p0=p0, n_control=n0, ratio=ratio, lift=lift,
                  alternative=alternative)
    row = evaluate_exact(ENGINE, claim, AT_MOST, nominal, rate, cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize(
    "p0,n0,ratio,lift", list(itertools.product(BASE_RATES, CONTROL_N, RATIOS, LIFTS))
)
def test_relative_undefined(calibration_report, p0, n0, ratio, lift):
    """How often ci_relative is None (no control conversions): recorded, not gated."""
    n1 = int(n0 * ratio)
    _, w0, _, w1 = _lattice(p0, lift, n0, n1)
    undefined = _engine_arrays(p0, lift, n0, n1, "two-sided", 1)["undefined"]
    rate = float(np.outer(w0, w1)[undefined].sum())
    cid = cell_id(ENGINE, "ci_relative_undefined", p0=p0,
                  n_control=n0, ratio=ratio, lift=lift)
    calibration_report.append(evaluate_exact(ENGINE, "ci_relative_undefined", REFERENCE, 0.0,
                                             rate, cid))


# --- The C1.5 checks (docs/dev/derivations/relative-lift-intervals.md, section 7) ---------------
# Two-sided 95% Fieller interval of compute_relative_interval with equal arms: coverage exactly
# 95%, and each tail within the band plus 0.002, as C1.5 set them. The last point has about 10
# conversions per arm; there C1.5 asked only that coverage not fall short and stay below 97.5%.

C15_POINTS = [(0.03, 0.0, 5_000), (0.03, 0.3, 5_000),
               (0.10, 1.0, 1_000), (0.01, 0.3, 50_000)]
C15_LOW_COUNTS = (0.02, 0.2, 500)


def _c15_rates(p0, lift, n):
    x0, w0, x1, w1 = _lattice(p0, lift, n, n)
    X0, X1 = np.meshgrid(x0, x1, indexing="ij")
    w = np.outer(w0, w1)
    rlo, rhi, undefined = _fieller(
        X0.astype(float), n, X1.astype(float), n, norm.ppf(0.975))
    out = dict(rlo=rlo, rhi=rhi, undefined=undefined)
    # The replica's Fieller interval is compute_relative_interval's; check a few outcomes.
    last0, last1 = X0.shape[0] - 1, X0.shape[1] - 1
    for i, j in [(last0 // 2, last1 // 2), (0, last1), (last0, 0)]:
        a, b = X1[i, j] / n, X0[i, j] / n
        got = compute_relative_interval(a, b, a * (1 - a) / n, b * (1 - b) / n)
        rel = None if out["undefined"][i, j] else (out["rlo"][i, j], out["rhi"][i, j])
        assert _same(rel, got), (i, j)
    # C1.5 counted an undefined interval as a miss.
    below = float(w[~out["undefined"] & (out["rhi"] < lift)].sum())
    above = float(w[~out["undefined"] & (out["rlo"] > lift)].sum())
    return 1 - below - above - float(w[out["undefined"]].sum()), below, above


@pytest.mark.parametrize("p0,lift,n", C15_POINTS)
def test_c15_fieller_binomial(calibration_report, p0, lift, n):
    cov, below, above = _c15_rates(p0, lift, n)
    grid = dict(p0=p0, lift=lift, n=n)
    rows = [
        evaluate_exact(ENGINE, "c15_relative_coverage", EXACTLY, 0.95, cov,
                       cell_id(ENGINE, "c15_relative_coverage", **grid)),
        evaluate_exact(ENGINE, "c15_relative_miss_below", EXACTLY, 0.025, below,
                       cell_id(ENGINE, "c15_relative_miss_below", **grid), slack=0.002),
        evaluate_exact(ENGINE, "c15_relative_miss_above", EXACTLY, 0.025, above,
                       cell_id(ENGINE, "c15_relative_miss_above", **grid), slack=0.002),
    ]
    calibration_report.extend(rows)
    for row in rows:
        assert row.passed, row.message()


def test_c15_fieller_low_counts(calibration_report):
    p0, lift, n = C15_LOW_COUNTS
    cov, below, above = _c15_rates(p0, lift, n)
    grid = dict(p0=p0, lift=lift, n=n)
    rows = [
        evaluate_exact(ENGINE, "c15_relative_miss", AT_MOST, 0.05, 1 - cov,
                       cell_id(ENGINE, "c15_relative_miss", **grid)),
        evaluate_exact(ENGINE, "c15_relative_miss_below", AT_MOST, 0.025, below,
                       cell_id(ENGINE, "c15_relative_miss_below", **grid)),
        evaluate_exact(ENGINE, "c15_relative_miss_above", AT_MOST, 0.025, above,
                       cell_id(ENGINE, "c15_relative_miss_above", **grid)),
    ]
    calibration_report.extend(rows)
    for row in rows:
        assert row.passed, row.message()
    assert cov <= 0.975, f"coverage {cov:.4f} above 97.5%"


def test_c15_fieller_lognormal_revenue(calibration_report):
    """Skewed revenue per visitor, 500 per arm, true lift +10%: simulated (not enumerable)."""
    reps, n, sigma, lift = 4_000, 500, 1.2, 0.1
    cid = cell_id(ENGINE, "c15_relative_coverage", design="lognormal", n=n, sigma=sigma,
                  lift=lift)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    covered = 0
    for _ in range(reps):
        x0 = rng.lognormal(0.0, sigma, n)
        x1 = rng.lognormal(math.log(1 + lift), sigma, n)
        low, high = compute_relative_interval(
            x1.mean(), x0.mean(), x1.var(ddof=1) / n, x0.var(ddof=1) / n
        )
        covered += low <= lift <= high
    row = evaluate(ENGINE, "c15_relative_coverage", EXACTLY, 0.95, covered / reps, reps, seed,
                   cid)
    calibration_report.append(row)
    assert row.passed, row.message()
