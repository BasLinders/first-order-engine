"""
Calibration cells of the tests on one sample and on paired samples, foe.hypothesis (roadmap C8.1,
docs/dev/derivations/sample-tests.md sections 4 and 7).

Exact cells, by enumeration of every outcome (the rates do not depend on a seed):

- one rate (section 4.1): n = 10 to 10,000, 160 true rates p from 0.0005 to 0.5, the test of
  H0: p = p0 at the true rate, two-sided at 5%, each tail separately (nominal 0.025). An interval
  that inverts the test misses p on each side with the same probabilities. Per band of expected
  events np:
  - corrected score (the default), from 5 expected events: the mean tail over the band is 0.025,
    and the largest tail stays within the maximum measured in the note (0.037 / 0.043 at 5-20,
    0.030 / 0.032 at 20-100, 0.028 from 100);
  - exact: every tail at most 0.025 at every rate;
  - mid-p and every test below 5 expected events: reference rows;
- paired rates (section 4.2): n = 10 to 500 pairs, discordant probability q from 0.02 to 0.7:
  - at lambda = 0, two-sided at 5%: Tango's test (McNemar's) from 20 expected discordant pairs
    has mean 0.05 and a largest rate within the note's 0.053; the exact conditional test is at
    most 0.05 everywhere; mid-p and below 20 pairs are reference rows;
  - Tango's interval, lambda from 0 to 0.2 (below q): each side misses with mean 0.025 from 5
    expected discordant pairs, the largest within the note's 0.031 (5-20) and 0.027 (from 20).

Exact cells are held to the band of a 20,000-replicate cell (_cells.evaluate_exact) plus, for a
largest value, the measured excess as slack; "at most 0.025 everywhere" is also asserted exactly.

Monte Carlo cells, through the public functions (sections 4.3 and 4.4), each tail at most 0.025
within 4 Monte Carlo standard errors:

- the t-test on normal data, n = 10, 100, 1,000;
- the routed test of a mean (``test_mean``) on lognormal data, log sd 1 at n = 10, 100, 1,000 and
  log sd 1.5 at n = 100, and per visitor (5% above zero, log sd 1, 10,000 visitors);
- the paired t-test on symmetric differences (both measurements lognormal, log sd 1), 10 and 100
  pairs.

Cells in SKEWED fail and are strict expected failures: no test of a mean holds on skewed data
that is not lognormal (section 5; Bahadur and Savage 1956): the routed test on Gamma(0.5) values
at n = 30 (both tails) and on Lomax(3) values at n = 100, and the paired t-test on skewed
differences (log sd 1.5 against Gamma(2), equal means) at 100 pairs. The cell in ROUTE_NEAR sits
at the tolerance and is not strict: lognormal data with log sd 1.5 at n = 100, lower tail about
0.04, from the samples the lognormality check rejects and sends to the t-test.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.special import gammaln

from _cells import AT_MOST, EXACTLY, REFERENCE, cell_id, evaluate, evaluate_exact, seed_for
from foe.hypothesis import test_mean, test_paired_means
from foe.stats import distributions as dist
from foe.stats.sample_tests import tango_z_array
from foe.stats.score import one_sample_score_z

pytestmark = pytest.mark.calibration

ENGINE = "sample_tests"
ALPHA = 0.05
TAIL = ALPHA / 2.0
Z = float(dist.norm.isf(TAIL))
STRICT = "FOE_CALIBRATION_SEED" not in os.environ
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

# --------------------------------------------------------------------------------------- #
# One rate, by enumeration
# --------------------------------------------------------------------------------------- #

RATE_N = (10, 30, 100, 300, 1000, 3000, 10000)
RATE_P = np.geomspace(0.0005, 0.5, 160)
BANDS = (("lt5", 0.0, 5.0), ("5-20", 5.0, 20.0),
         ("20-100", 20.0, 100.0), ("ge100", 100.0, math.inf))
# Largest tail (upper, lower) measured in the note, section 4.1, per band.
SCORE_MAX = {"5-20": (0.037, 0.043), "20-100": (0.030, 0.032), "ge100": (0.028, 0.028)}


def _rate_tails(method, n, p):
    """(upper, lower) rejection probabilities of the two-sided 5% test of p0 = p."""
    x = np.arange(n + 1)
    pmf = dist.binom.pmf(x, n, p)
    if method == "score":
        z = one_sample_score_z(x, n, p)
        up, low = z > Z, z < -Z
    else:
        upper = dist.binom.sf(x - 1, n, p)
        lower = dist.binom.cdf(x, n, p)
        if method == "mid-p":
            upper, lower = upper - 0.5 * pmf, lower - 0.5 * pmf
        up, low = upper < TAIL, lower < TAIL
    return float(pmf[up].sum()), float(pmf[low].sum())


def _rate_grid(method):
    """{band: [(upper, lower), ...]} over every n and p."""
    out = {name: [] for name, _, _ in BANDS}
    for n in RATE_N:
        for p in RATE_P:
            e = n * p
            band = next(name for name, lo, hi in BANDS if lo <= e < hi)
            out[band].append(_rate_tails(method, n, p))
    return out


_RATE = {}


def _rate(method):
    if method not in _RATE:
        _RATE[method] = _rate_grid(method)
    return _RATE[method]


def _record(report, row):
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.mark.parametrize("band", ["5-20", "20-100", "ge100"])
def test_score_tails_by_band(calibration_report, band):
    tails = np.array(_rate("score")[band])
    for j, side in enumerate(("upper", "lower")):
        cid = cell_id(ENGINE, "rate_tail_mean", method="score", band=band, tail=side)
        _record(calibration_report, evaluate_exact(
            ENGINE, "rate_tail_mean", EXACTLY, TAIL, float(tails[:, j].mean()), cid))
        cid = cell_id(ENGINE, "rate_tail_max", method="score", band=band, tail=side)
        _record(calibration_report, evaluate_exact(
            ENGINE, "rate_tail_max", AT_MOST, TAIL, float(tails[:, j].max()), cid,
            slack=SCORE_MAX[band][j] - TAIL))


def test_exact_tails_never_exceed_nominal(calibration_report):
    tails = np.vstack([np.array(v) for v in _rate("exact").values()])
    for j, side in enumerate(("upper", "lower")):
        worst = float(tails[:, j].max())
        cid = cell_id(ENGINE, "rate_tail_max", method="exact", band="all", tail=side)
        _record(calibration_report, evaluate_exact(ENGINE, "rate_tail_max", AT_MOST, TAIL,
                                                   worst, cid))
        assert worst <= TAIL + 1e-12, (side, worst)


@pytest.mark.parametrize("method", ["score", "exact", "mid-p"])
def test_rate_reference_rows(calibration_report, method):
    for band, tails in _rate(method).items():
        if method == "score" and band != "lt5":
            continue
        t = np.array(tails)
        for j, side in enumerate(("upper", "lower")):
            cid = cell_id(ENGINE, "rate_tail_mean", method=method, band=band, tail=side)
            calibration_report.append(evaluate_exact(
                ENGINE, "rate_tail_mean", REFERENCE, TAIL, float(t[:, j].mean()), cid))


# --------------------------------------------------------------------------------------- #
# Paired rates, by enumeration over (b, c)
# --------------------------------------------------------------------------------------- #

PAIR_N = (10, 20, 50, 100, 200, 500)
PAIR_Q = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
PAIR_LAMBDA = (0.0, 0.05, 0.1, 0.2)
MCNEMAR_MAX = 0.053
TANGO_MAX = {"5-20": 0.031, "ge20": 0.027}


def _tables(n):
    b, c = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = b + c <= n
    return b[keep].astype(float), c[keep].astype(float)


def _weights(n, b, c, q, lam):
    p12, p21 = (q + lam) / 2.0, (q - lam) / 2.0
    rest = n - b - c
    logw = (gammaln(n + 1) - gammaln(b + 1) - gammaln(c + 1) - gammaln(rest + 1)
            + b * math.log(p12) + c * math.log(p21) + rest * math.log1p(-q))
    return np.exp(logw)


def _paired_zero(n, q):
    """Two-sided 5% rejection rates at lambda = 0: (Tango, exact conditional, mid-p)."""
    b, c = _tables(n)
    w = _weights(n, b, c, q, 0.0)
    z = tango_z_array(b, c, n, 0.0)
    m = b + c
    lo = np.minimum(b, c)
    exact = np.minimum(1.0, 2.0 * dist.binom.cdf(lo, m, 0.5))
    exact = np.where(m == 0, 1.0, exact)
    midp = np.where(m == 0, 1.0, exact - dist.binom.pmf(b, m, 0.5))
    return (float(w[np.abs(z) > Z].sum()), float(w[exact < ALPHA].sum()),
            float(w[midp < ALPHA].sum()))


def _tango_miss(n, q, lam):
    """(lower limit above lambda, upper limit below lambda) probabilities."""
    b, c = _tables(n)
    w = _weights(n, b, c, q, lam)
    z = tango_z_array(b, c, n, lam)
    return float(w[z > Z].sum()), float(w[z < -Z].sum())


def _pair_band(e, edges):
    return next(name for name, lo, hi in edges if lo <= e < hi)


def test_paired_tests_at_zero(calibration_report):
    edges = (("lt20", 0.0, 20.0), ("ge20", 20.0, math.inf))
    rates = {"lt20": [], "ge20": []}
    for n in PAIR_N:
        for q in PAIR_Q:
            rates[_pair_band(n * q, edges)].append(_paired_zero(n, q))
    every = np.array(rates["lt20"] + rates["ge20"])
    big = np.array(rates["ge20"])
    cid = cell_id(ENGINE, "paired_rejection_mean", method="tango", band="ge20")
    _record(calibration_report, evaluate_exact(ENGINE, "paired_rejection_mean", EXACTLY, ALPHA,
                                               float(big[:, 0].mean()), cid))
    cid = cell_id(ENGINE, "paired_rejection_max", method="tango", band="ge20")
    _record(calibration_report, evaluate_exact(ENGINE, "paired_rejection_max", AT_MOST, ALPHA,
                                               float(big[:, 0].max()), cid,
                                               slack=MCNEMAR_MAX - ALPHA))
    worst = float(every[:, 1].max())
    cid = cell_id(ENGINE, "paired_rejection_max", method="exact", band="all")
    _record(calibration_report, evaluate_exact(ENGINE, "paired_rejection_max", AT_MOST, ALPHA,
                                               worst, cid))
    assert worst <= ALPHA + 1e-12
    for band, rows in rates.items():
        t = np.array(rows)
        for j, method in ((0, "tango"), (2, "mid-p")):
            if method == "tango" and band == "ge20":
                continue
            cid = cell_id(ENGINE, "paired_rejection_mean", method=method, band=band)
            calibration_report.append(evaluate_exact(
                ENGINE, "paired_rejection_mean", REFERENCE, ALPHA, float(t[:, j].mean()), cid))


def test_tango_interval_sides(calibration_report):
    edges = (("lt5", 0.0, 5.0), ("5-20", 5.0, 20.0), ("ge20", 20.0, math.inf))
    miss = {name: [] for name, _, _ in edges}
    for n in PAIR_N:
        for q in PAIR_Q:
            for lam in PAIR_LAMBDA:
                if lam < q:
                    miss[_pair_band(n * q, edges)].append(_tango_miss(n, q, lam))
    for band, rows in miss.items():
        t = np.array(rows)
        for j, side in enumerate(("lower_above", "upper_below")):
            kind = REFERENCE if band == "lt5" else EXACTLY
            cid = cell_id(ENGINE, "tango_miss_mean", band=band, side=side)
            _record(calibration_report, evaluate_exact(ENGINE, "tango_miss_mean", kind, TAIL,
                                                       float(t[:, j].mean()), cid))
            if band != "lt5":
                cid = cell_id(ENGINE, "tango_miss_max", band=band, side=side)
                _record(calibration_report, evaluate_exact(
                    ENGINE, "tango_miss_max", AT_MOST, TAIL, float(t[:, j].max()), cid,
                    slack=TANGO_MAX[band] - TAIL))


# --------------------------------------------------------------------------------------- #
# Means, by Monte Carlo through the public functions
# --------------------------------------------------------------------------------------- #

MC_REPS = {"normal": 10_000, "paired_symmetric": 10_000, "paired_skewed": 10_000}
ROUTED_REPS = 2_000


def _draw(kind, n, rng):
    """(values, true mean) for one-sample kinds; (differences, true mean) for paired kinds."""
    if kind == "normal":
        return rng.normal(1.0, 1.0, n), 1.0
    if kind.startswith("lognormal"):
        sd = float(kind.split("_")[1])
        return rng.lognormal(0.0, sd, n), math.exp(sd * sd / 2.0)
    if kind == "per_visitor":
        buy = rng.random(n) < 0.05
        return np.where(buy, rng.lognormal(0.0, 1.0, n), 0.0), 0.05 * math.exp(0.5)
    if kind == "gamma_0.5":
        return rng.gamma(0.5, 1.0, n), 0.5
    if kind == "lomax_3":
        return rng.pareto(3.0, n), 0.5  # Lomax(3), scale 1: mean 1 / (3 - 1)
    if kind == "paired_symmetric":
        return rng.lognormal(0.0, 1.0, n) - rng.lognormal(0.0, 1.0, n), 0.0
    if kind == "paired_skewed":
        mean = math.exp(1.5 * 1.5 / 2.0)
        return rng.lognormal(0.0, 1.5, n) - rng.gamma(2.0, mean / 2.0, n), 0.0
    raise ValueError(kind)


def _mc_cell(kind, n, reps, seed):
    """Shares of data sets whose test rejects in the upper and in the lower tail at 5%."""
    rng = np.random.default_rng(seed)
    upper = lower = 0
    for _ in range(reps):
        x, mu = _draw(kind, n, rng)
        if kind.startswith("paired"):
            r = test_paired_means(differences=x, null_value=mu)
        elif kind == "normal":
            r = test_mean(x, null_value=mu, method="t")
        else:
            r = test_mean(x, null_value=mu)
        if r.p_value is not None and r.p_value < ALPHA:
            if r.estimate > mu:
                upper += 1
            else:
                lower += 1
    return upper / reps, lower / reps


MC_CELLS = [
    ("normal", 10), ("normal", 100), ("normal", 1000),
    ("lognormal_1", 10), ("lognormal_1", 100), ("lognormal_1", 1000), ("lognormal_1.5", 100),
    ("per_visitor", 10_000),
    ("paired_symmetric", 10), ("paired_symmetric", 100),
    ("gamma_0.5", 30), ("lomax_3", 100), ("paired_skewed", 100),
]
# Cells that fail (section 5): (kind, n, tail).
SKEWED = {("gamma_0.5", 30, "upper"), ("gamma_0.5", 30, "lower"), ("lomax_3", 100, "lower"),
          ("paired_skewed", 100, "lower")}
# Near the tolerance, not strict: on lognormal data with log sd 1.5 the check rejects about 6% of
# samples of 100, and those go to the t-test, which rejects low in about a fifth of them; the
# lognormal test alone has tails 0.026 and 0.029, the route 0.025 and about 0.04.
ROUTE_NEAR = {("lognormal_1.5", 100, "lower")}

_MC = {}


def _reps(kind):
    return MC_REPS.get(kind, ROUTED_REPS)


def _mc_job(kind, n):
    cid = cell_id(ENGINE, "mean_tails", kind=kind, n=n)
    return kind, n, _reps(kind), seed_for(cid)


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute the Monte Carlo cells in WORKERS processes."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [_mc_job(k, n) for k, n in MC_CELLS if (k, n) not in _MC]
    if WORKERS > 1 and selected > len(MC_CELLS) and jobs:
        with ProcessPoolExecutor(WORKERS) as pool:
            for job, result in zip(jobs, pool.map(_mc_cell, *zip(*jobs))):
                _MC[job[:2]] = result
    yield


def _mc(kind, n):
    if (kind, n) not in _MC:
        _MC[(kind, n)] = _mc_cell(*_mc_job(kind, n))
    return _MC[(kind, n)]


def _mc_params():
    for kind, n in MC_CELLS:
        for side in ("upper", "lower"):
            marks = ()
            if (kind, n, side) in SKEWED:
                marks = pytest.mark.xfail(
                    reason="no test of a mean holds on skewed data that is not lognormal "
                           "(sample-tests.md section 5)", strict=STRICT)
            elif (kind, n, side) in ROUTE_NEAR:
                marks = pytest.mark.xfail(
                    reason="lognormal samples the check rejects go to the t-test", strict=False)
            yield pytest.param(kind, n, side, marks=marks, id=f"{kind}-{n}-{side}")


@pytest.mark.parametrize("kind,n,side", list(_mc_params()))
def test_mean_tails(calibration_report, kind, n, side):
    upper, lower = _mc(kind, n)
    estimate = upper if side == "upper" else lower
    job = _mc_job(kind, n)
    cid = cell_id(ENGINE, "mean_tail", kind=kind, n=n, tail=side)
    _record(calibration_report, evaluate(ENGINE, "mean_tail", AT_MOST, TAIL, estimate, job[2],
                                         job[3], cid))
