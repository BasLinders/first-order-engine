"""
Calibration of the per-challenger rows of the continuous engine (`mean_comparisons` of the Welch,
pooled and Gamma routes; docs/dev/derivations/continuous-means.md, section 10).

20,000 replicates a design, computed on arrays from each arm's size, mean and variance;
`test_arrays_match_the_engine` checks them against the engine's functions. The lognormal rows'
intervals are in test_continuous_metrics, the delta-method rows in test_ratio_metrics.

Designs:
- per visitor (Welch and Gamma rows): CONVERSION of the visitors buy, spend per buyer Gamma with
  shape 2; 10,000 or 40,000 control visitors, challengers of 0.25, 1 or 4 times that;
- per order (pooled rows): normal values, 50 or 200 control rows, the same ratios.
One challenger, a true lift of 0% or 30%; and three challengers with no lift.

Gated: each tail of the interval for the difference and for the ratio misses at most alpha / 2;
with three challengers, any rejection after Holm's correction of the rows' p-values (what
`analyze(secondary=...)` does with them) at most alpha. Heavy tails are test_continuous_metrics'
subject: the Welch and Gamma rows are the same tests and share their limits there.
With unequal arms the mean of the smaller one is still skewed at these sizes, and the tail on its
side misses too often. SKEWED: cells more than 5 Monte Carlo standard errors over the tolerance, strict
expected failures. NEAR_TOLERANCE: over nominal and within 5 of it, not strict (the convention of
test_continuous_metrics).

The designs run in FOE_CALIBRATION_WORKERS processes.
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.stats import t as t_dist

from _cells import AT_MOST, cell_id, evaluate, seed_for
from foe.continuous.comparisons import (
    gamma_mean_comparisons,
    pooled_mean_comparisons,
    welch_mean_comparisons,
)
from foe.continuous.gamma_means import fit_gamma_means
from foe.core.models import AnalysisUnit
from foe.stats.multiple_testing import holm

pytestmark = pytest.mark.calibration

ENGINE = "mean_comparisons"
ALPHA = 0.05
REPS = 20_000
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
STRICT = "FOE_CALIBRATION_SEED" not in os.environ
CONVERSION = 0.05
SHAPE = 2.0
MEAN = 50.0  # spend per buyer, and the normal values' mean
SD = 15.0
RATIOS = (0.25, 1.0, 4.0)
LIFTS = (0.0, 0.3)
CONTROL_N = {"visitor": (10_000, 40_000), "order": (50, 200)}
METHODS = {"visitor": ("welch", "gamma"), "order": ("pooled",)}
DESIGNS = [(kind, n, ratio, lift, 1) for kind in CONTROL_N
           for n, ratio, lift in itertools.product(CONTROL_N[kind], RATIOS, LIFTS)]
FAMILIES = [(kind, n, ratio, 0.0, 3) for kind in CONTROL_N
            for n, ratio in itertools.product(CONTROL_N[kind], RATIOS)]
CLAIMS = [(m, scale, tail) for m in ("welch", "gamma", "pooled")
          for scale in ("difference", "ratio") for tail in ("below", "above")]
SKEWED = {
    ("welch", "difference", "below", "visitor", 10_000, 0.25, 0.3),
    ("welch", "ratio", "below", "visitor", 10_000, 0.25, 0.3),
    ("gamma", "difference", "below", "visitor", 10_000, 0.25, 0.3),
}
NEAR_TOLERANCE = {
    (method, scale, "below", "visitor", n, 0.25, lift)
    for method, scale in (("welch", "difference"), ("welch", "ratio"), ("gamma", "difference"))
    for n, lift in ((10_000, 0.0), (40_000, 0.0), (40_000, 0.3))
} | {("welch", "ratio", "above", "visitor", 10_000, 4.0, 0.3)}


def _arm(rng, kind, n, lift, reps):
    """Per replicate: n, mean and variance of all values, buyers, their mean and variance."""
    if kind == "order":
        mean = rng.normal(MEAN * (1 + lift), SD / np.sqrt(n), reps)
        var = SD ** 2 * rng.chisquare(n - 1, reps) / (n - 1)
        return dict(n=n, mean=mean, var=var)
    k = rng.binomial(n, CONVERSION, reps)
    total, square = np.empty(reps), np.empty(reps)
    for s in range(0, reps, 500):
        size = k[s:s + 500]
        draws = rng.gamma(SHAPE, MEAN * (1 + lift) / SHAPE, size.sum())
        starts = np.concatenate([[0], np.cumsum(size)[:-1]])
        total[s:s + 500] = np.add.reduceat(draws, starts)
        square[s:s + 500] = np.add.reduceat(draws * draws, starts)
    return _summaries(n, k, total, square)


def _summaries(n, k, total, square):
    mean, spend = total / n, total / k
    return dict(n=n, mean=mean, var=(square - n * mean ** 2) / (n - 1), k=k, spend=spend,
                spend_var=(square - k * spend ** 2) / (k - 1))


def _df(v1, d1, v0, d0):
    return (v1 + v0) ** 2 / (v1 ** 2 / d1 + v0 ** 2 / d0)


def _fieller(m1, m0, v1, v0, crit):
    a = m0 ** 2 - crit ** 2 * v0
    root = np.sqrt(np.maximum((m1 * m0) ** 2 - a * (m1 ** 2 - crit ** 2 * v1), 0.0))
    ok = a > 0
    safe = np.where(ok, a, 1.0)
    return (np.where(ok, (m1 * m0 - root) / safe, -np.inf),
            np.where(ok, (m1 * m0 + root) / safe, np.inf))


def _hurdle(arm):
    p = arm["k"] / arm["n"]
    v_spend = arm["spend_var"] / arm["spend"] ** 2 / arm["k"]
    v_p = (1 - p) / (arm["n"] * p)
    v = v_spend + v_p
    return np.log(arm["mean"]), v, v ** 2 / (
        v_spend ** 2 / (arm["k"] - 1) + v_p ** 2 / (arm["n"] - 1))


def rows(method, arms):
    """Per challenger: difference (low, high), ratio (low, high) and p-value arrays."""
    c, out = arms[0], []
    pooled_df = sum(a["n"] for a in arms) - len(arms)
    mse = sum((a["n"] - 1) * a["var"] for a in arms) / pooled_df
    for a in arms[1:]:
        diff = a["mean"] - c["mean"]
        if method == "gamma":
            (b1, v1, d1), (b0, v0, d0) = _hurdle(a), _hurdle(c)
            df = _df(v1, d1, v0, d0)
            se = np.sqrt(v1 + v0)
            half = t_dist.ppf(1 - ALPHA / 2, df) * se
            ratio = np.exp(b1 - b0 - half), np.exp(b1 - b0 + half)
            p = 2 * t_dist.sf(np.abs(b1 - b0) / se, df)
            w1, w0 = a["mean"] ** 2 * v1, c["mean"] ** 2 * v0
            half = t_dist.ppf(1 - ALPHA / 2, _df(w1, d1, w0, d0)) * np.sqrt(w1 + w0)
        else:
            if method == "pooled":
                v1, v0, df = mse / a["n"], mse / c["n"], pooled_df
            else:
                v1, v0 = a["var"] / a["n"], c["var"] / c["n"]
                df = _df(v1, a["n"] - 1, v0, c["n"] - 1)
            crit, se = t_dist.ppf(1 - ALPHA / 2, df), np.sqrt(v1 + v0)
            ratio = _fieller(a["mean"], c["mean"], v1, v0, crit)
            p = 2 * t_dist.sf(np.abs(diff) / se, df)
            half = crit * se
        out.append(((diff - half, diff + half), ratio, p))
    return out


_RESULTS = {}


def _design(design):
    if design not in _RESULTS:
        _RESULTS[design] = _simulate(design)
    return _RESULTS[design]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design in WORKERS processes first."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 20:
        designs = [d for d in DESIGNS + FAMILIES if d not in _RESULTS]
        with ProcessPoolExecutor(WORKERS) as pool:
            _RESULTS.update(zip(designs, pool.map(_simulate, designs)))
    yield


def _simulate(design):
    kind, n, ratio, lift, k = design
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "design", design=design)))
    arms = [_arm(rng, kind, n, 0.0, REPS)] + [
        _arm(rng, kind, int(n * ratio), lift, REPS) for _ in range(k)]
    rate = CONVERSION if kind == "visitor" else 1.0
    truth = {"difference": MEAN * rate * lift, "ratio": 1.0 + lift}
    found = {}
    for method in METHODS[kind]:
        got = rows(method, arms)
        if k > 1:
            p = np.sort(np.column_stack([r[2] for r in got]), axis=1)
            found[method] = float(np.mean(p[:, 0] * k <= ALPHA))
            continue
        for scale, (low, high) in zip(("difference", "ratio"), got[0][:2]):
            found[method, scale, "below"] = float(np.mean(high < truth[scale]))
            found[method, scale, "above"] = float(np.mean(low > truth[scale]))
    return found


def _check(report, claim, nominal, value, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, AT_MOST, nominal, value, REPS, seed_for(cid), cid)
    report.append(row)
    assert row.passed, row.message()


def _params():
    for design, claim in itertools.product(DESIGNS, CLAIMS):
        if claim[0] in METHODS[design[0]]:
            key = claim + design[:4]
            marks = []
            if key in SKEWED or key in NEAR_TOLERANCE:
                marks = [pytest.mark.xfail(strict=STRICT and key in SKEWED,
                                           reason="skewed mean of the smaller arm")]
            yield pytest.param(design, claim, id="-".join(map(str, key)), marks=marks)


@pytest.mark.parametrize("design, claim", _params())
def test_interval_tails(calibration_report, design, claim):
    kind, n, ratio, lift, _ = design
    method, scale, tail = claim
    _check(calibration_report, "interval_tail", ALPHA / 2, _design(design)[claim], method=method,
           scale=scale, tail=tail, kind=kind, n=n, ratio=ratio, lift=lift)


@pytest.mark.parametrize("design", FAMILIES, ids=str)
def test_holm_over_three_challengers(calibration_report, design):
    kind, n, ratio, _, k = design
    for method in METHODS[kind]:
        _check(calibration_report, "familywise_error", ALPHA, _design(design)[method],
               method=method, kind=kind, n=n, ratio=ratio, challengers=k)


def test_arrays_match_the_engine():
    """The arrays against the engine's functions, and the smallest p-value times three against
    Holm's first step."""
    rng = np.random.default_rng(1)
    labels = ["A", "B", "C", "D"]
    for _ in range(20):
        sizes = [2000, 500, 2000, 4000]
        data = [np.where(rng.random(n) < CONVERSION, rng.gamma(SHAPE, MEAN / SHAPE, n), 0.0)
                for n in sizes]
        arms = [_summaries(n, np.array([(x > 0).sum()]), np.array([x.sum()]),
                           np.array([(x * x).sum()])) for n, x in zip(sizes, data)]
        engine = {
            "welch": welch_mean_comparisons(labels, data, "A", ALPHA),
            "pooled": pooled_mean_comparisons(labels, data, "A", ALPHA),
            "gamma": gamma_mean_comparisons(
                fit_gamma_means(labels, data, AnalysisUnit.PER_VISITOR), "A", ALPHA),
        }
        for method, expected in engine.items():
            for (diff, ratio, p), row in zip(rows(method, arms), expected):
                got = [float(v[0]) for v in (*diff, *ratio, p)]
                assert got == pytest.approx([row.ci_low, row.ci_high, row.ratio_ci_low,
                                             row.ratio_ci_high, row.p_value], rel=1e-7)
            ps = [row.p_value for row in expected]
            assert min(holm(ps)) == pytest.approx(min(1.0, 3 * min(ps)))
