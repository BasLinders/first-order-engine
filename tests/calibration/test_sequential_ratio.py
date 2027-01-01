"""
Calibration cells of the sequential tests of a ratio metric (revenue per order, buyers as the
randomisation unit), roadmap B2 (docs/dev/derivations/sequential-means.md, section 7.3).

B1's worlds (``_sequential_means``): buyers arrive daily with 1 + Poisson(0.2) ("single") or
Geometric(0.25) ("heavy") orders, log order value 4 + u + e with a buyer effect u ~ N(0,
sigma_u) and e ~ N(0, 0.8); 10 / 50 / 200 control buyers a day, 14 and 28 days, the challenger
with as many buyers or a quarter of them; 10,000 trajectories a design. Each look's ratio and
delta-method variance come from the six cumulative sums through ``ratio_estimates``, as the
engines compute them. The mixture sequential test (mSPRT) uses tau for an MDE of 10% of the mean
order value; the group-sequential test O'Brien-Fleming-type spending with information from the
buyers.

Claims (docs/dev/design/calibration-gate.md, section 4), each test separately:

- false crossings on each side, at most alpha / 2 (B1's tail check): under equal ratios, the
  share of trajectories that cross at some look with a positive (negative) difference at the
  first crossing;
- intervals at a true lift of 5%, equal arms, 28 days, simultaneous non-coverage at most alpha:
  the mSPRT's always-valid interval (read from the LLR at the true difference, as in
  test_msprt_means), and the group-sequential test's repeated intervals for the difference and
  for the relative lift (Fieller's at c).

HEAVY_TAILS: with a quarter of the buyers in the challenger and few buyers a day, the
delta-method statistic is skewed as Welch's is (section 7.3), and the group-sequential test
exceeds alpha / 2 on one side. NEAR_TOLERANCE as in test_msprt_means.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, cell_id, evaluate, seed_for
from _sequential_means import (
    ALPHA,
    STRICT,
    Designs,
    chunks,
    ratio_looks,
    true_order_value,
)
from foe.sequential import GSDEngine, GSDSpendingMethod, SequentialEngine
from foe.stats.group_sequential import boundaries
from foe.stats.mixture_sequential import mixture_llr
from foe.stats.ratio_metric import ratio_estimates

pytestmark = pytest.mark.calibration

ENGINE = "sequential_ratio"
REPS = 10_000
BETA = 0.2
BOUND = math.log(1.0 / ALPHA)
MDE = 0.10
LIFT = 0.05

KINDS = ("single", "heavy")
SIGMAS = (0.0, 1.0)
PER_DAY = (10, 50, 200)
DAYS = (14, 28)
RATIOS = (1.0, 0.25)
TESTS = ("msprt", "gsd")
SIDES = ("positive", "negative")

NULL_DESIGNS = list(itertools.product(KINDS, SIGMAS, PER_DAY, DAYS, RATIOS))
SIDE_GRID = [(t, side, *d) for d in NULL_DESIGNS for t in TESTS for side in SIDES]
COVERAGE_DESIGNS = list(itertools.product(KINDS, SIGMAS, PER_DAY))
INTERVALS = ("always_valid", "repeated", "repeated_relative")
COVERAGE_GRID = [(i, *d) for d in COVERAGE_DESIGNS for i in INTERVALS]

# Expected failures from the committed run, keyed by (claim, *cell); the estimate follows each
# key. HEAVY_TAILS: more than 5 MC standard errors over the tolerance, every one with a quarter
# of the buyers in the challenger and on the side of a negative difference. NEAR_TOLERANCE: more
# than 1 MC SE above nominal and within 5 MC SE of the tolerance.
HEAVY_TAILS = {
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 10, 14, 0.25),  # 0.0767
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 10, 28, 0.25),  # 0.0653
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 50, 14, 0.25),  # 0.0406
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 1.0, 10, 14, 0.25),  # 0.1231
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 1.0, 10, 28, 0.25),  # 0.1126
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 1.0, 200, 14, 0.25),  # 0.0528
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 1.0, 200, 28, 0.25),  # 0.0475
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 1.0, 50, 14, 0.25),  # 0.0734
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 1.0, 50, 28, 0.25),  # 0.0686
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 10, 14, 0.25),  # 0.0909
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 10, 28, 0.25),  # 0.0769
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 50, 14, 0.25),  # 0.0486
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 50, 28, 0.25),  # 0.0467
    ('false_crossing_side', 'gsd', 'negative', 'single', 1.0, 10, 14, 0.25),  # 0.1300
    ('false_crossing_side', 'gsd', 'negative', 'single', 1.0, 10, 28, 0.25),  # 0.1063
    ('false_crossing_side', 'gsd', 'negative', 'single', 1.0, 200, 14, 0.25),  # 0.0565
    ('false_crossing_side', 'gsd', 'negative', 'single', 1.0, 200, 28, 0.25),  # 0.0542
    ('false_crossing_side', 'gsd', 'negative', 'single', 1.0, 50, 14, 0.25),  # 0.0810
    ('false_crossing_side', 'gsd', 'negative', 'single', 1.0, 50, 28, 0.25),  # 0.0689
    ('false_crossing_side', 'msprt', 'negative', 'heavy', 0.0, 10, 14, 0.25),  # 0.0623
    ('false_crossing_side', 'msprt', 'negative', 'heavy', 0.0, 10, 28, 0.25),  # 0.0699
}
NEAR_TOLERANCE = {
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 200, 14, 0.25),  # 0.0292
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 200, 14, 1.0),  # 0.0271
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 200, 28, 0.25),  # 0.0313
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 200, 28, 1.0),  # 0.0293
    ('false_crossing_side', 'gsd', 'negative', 'heavy', 0.0, 50, 28, 0.25),  # 0.0345
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 200, 14, 0.25),  # 0.0358
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 200, 28, 0.25),  # 0.0327
    ('false_crossing_side', 'gsd', 'negative', 'single', 0.0, 200, 28, 1.0),  # 0.0273
    ('false_crossing_side', 'gsd', 'positive', 'heavy', 0.0, 10, 14, 1.0),  # 0.0273
    ('false_crossing_side', 'gsd', 'positive', 'heavy', 0.0, 10, 28, 1.0),  # 0.0277
    ('false_crossing_side', 'msprt', 'negative', 'heavy', 0.0, 50, 28, 0.25),  # 0.0277
    ('interval_noncoverage', 'repeated', 'heavy', 0.0, 10),  # 0.0542
    ('interval_noncoverage', 'repeated_relative', 'heavy', 0.0, 10),  # 0.0535
}

DESIGNS = Designs()


def _tau(sigma_u):
    return (MDE * true_order_value(sigma_u)) ** 2


def _bounds(units, control_units):
    info = units * control_units / (units + control_units)
    t = (units + control_units) / (units[-1] + control_units[-1])
    spent = [GSDEngine.lan_demets_alpha_spent(ALPHA, float(x), GSDSpendingMethod.OBRIEN_FLEMING)
             for x in t]
    return boundaries(info, spent, 2)


def _sides(crossed, d):
    any_ = crossed.any(1)
    sign = d[np.arange(d.shape[0]), np.where(any_, crossed.argmax(1), 0)]
    return np.array([(any_ & (sign > 0)).sum(), (any_ & (sign < 0)).sum()])


@DESIGNS
def _null(kind, sigma_u, per_day, days, ratio):
    """Shares of trajectories crossing first with a positive and a negative difference, for the
    mSPRT and the group-sequential test."""
    cid = cell_id(ENGINE, "draws", kind=kind, sigma_u=sigma_u, per_day=per_day, days=days,
                  ratio=ratio)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    hits = {t: np.zeros(2) for t in TESTS}
    c = None
    for reps in chunks(REPS):
        looks = ratio_looks(rng, reps, days, per_day, ratio, kind, sigma_u)
        if c is None:
            c = _bounds(looks.units, looks.control_units)
        d, v = looks.diff, looks.variance
        hits["msprt"] += _sides(mixture_llr(d, v, _tau(sigma_u)) >= BOUND, d)
        ok = np.isfinite(v) & (v > 0)
        z = np.where(ok, d / np.sqrt(np.where(ok, v, 1.0)), 0.0)
        hits["gsd"] += _sides(np.abs(z) >= c, d)
    return {t: dict(zip(SIDES, hits[t] / REPS)) for t in TESTS}, seed


@DESIGNS
def _coverage(kind, sigma_u, per_day):
    """Shares of trajectories whose interval misses the truth at some look, 28 days, equal arms,
    the challenger's order values 5% higher."""
    days = 28
    cid = cell_id(ENGINE, "draws", kind=kind, sigma_u=sigma_u, per_day=per_day, days=days,
                  ratio=1.0, lift=LIFT)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    theta, rho = LIFT * true_order_value(sigma_u), 1.0 + LIFT
    missed = dict.fromkeys(INTERVALS, 0)
    c = None
    for reps in chunks(REPS):
        looks = ratio_looks(rng, reps, days, per_day, 1.0, kind, sigma_u, lift=LIFT)
        if c is None:
            c = _bounds(looks.units, looks.control_units)
        d, v = looks.diff, looks.variance
        llr = mixture_llr(d - theta, v, _tau(sigma_u))
        missed["always_valid"] += int((llr >= BOUND).any(1).sum())
        missed["repeated"] += int(((d - theta) ** 2 >= c * c * v).any(1).sum())
        rel = (looks.estimate - rho * looks.control_estimate) ** 2 >= c * c * (
            looks.variance_var + rho * rho * looks.variance_ctrl
        )
        missed["repeated_relative"] += int(rel.any(1).sum())
    return {k: m / REPS for k, m in missed.items()}, seed


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="the delta-method statistic is skewed with unequal arms (B2 §7.3)",
            strict=STRICT,
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (B2 §7.3)", strict=False)
    return ()


def _params(claim, names, cells):
    return pytest.mark.parametrize(
        names, [pytest.param(*c, marks=_marks((claim, *c))) for c in cells]
    )


def _record(report, claim, nominal, estimate, seed, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, AT_MOST, nominal, estimate, REPS, seed, cid)
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [("_null", d) for d in NULL_DESIGNS] + [("_coverage", d)
             for d in COVERAGE_DESIGNS]
    DESIGNS.precompute(jobs, selected, __name__)
    yield


@_params("false_crossing_side", "test,side,kind,sigma_u,per_day,days,ratio", SIDE_GRID)
def test_false_crossings_per_side(calibration_report, test, side, kind, sigma_u, per_day, days,
                                  ratio):
    rates, seed = _null(kind, sigma_u, per_day, days, ratio)
    _record(calibration_report, "false_crossing_side", ALPHA / 2, rates[test][side], seed,
            test=test, side=side, kind=kind, sigma_u=sigma_u, per_day=per_day, days=days,
            ratio=ratio)


@_params("interval_noncoverage", "interval,kind,sigma_u,per_day", COVERAGE_GRID)
def test_interval_coverage(calibration_report, interval, kind, sigma_u, per_day):
    missed, seed = _coverage(kind, sigma_u, per_day)
    _record(calibration_report, "interval_noncoverage", ALPHA, missed[interval], seed,
            interval=interval, kind=kind, sigma_u=sigma_u, per_day=per_day, days=28, lift=LIFT)


def test_simulation_matches_the_engines():
    """Both engines on the six cumulative sums give the simulation's ratios, variances and
    statistics."""
    rng = np.random.default_rng(1231)
    days, per_day = 10, 30
    sums = {}
    for label, scale in (("Control", 1.0), ("B", 1.2)):
        k = days * per_day
        n = rng.geometric(0.25, k)
        owner = np.repeat(np.arange(k), n)
        s = scale * np.bincount(owner, weights=np.exp(4.0 + rng.normal(0, 0.8, owner.size)),
                                minlength=k)
        n = n.astype(float)
        cum = [x.reshape(days, per_day).sum(1).cumsum()
                         for x in (s, n, s * s, n * n, s * n)]
        sums[label] = (np.arange(1, days + 1) * per_day, *cum)
    rows = [dict(measurement_date=i, variant_name=label, units=int(u[i]), sum=s[i],
                 sum_denominator=n[i], sum_sq=ss[i], sum_denominator_sq=nn[i], sum_cross=sn[i])
            for label, (u, s, n, ss, nn, sn) in sums.items() for i in range(days)]
    df = pd.DataFrame(rows)
    r_c, v_c, _, _ = ratio_estimates(*sums["Control"])
    r_v, v_v, _, _ = ratio_estimates(*sums["B"])
    tau = _tau(0.0)
    (m,) = SequentialEngine().process_mean_trajectory(df, mde=math.sqrt(tau), alpha=ALPHA,
                                                      beta=BETA)
    a = m.to_arrays()
    np.testing.assert_allclose(a["observed_diff"], r_v - r_c, rtol=1e-12)
    np.testing.assert_allclose(a["variance"], v_v + v_c, rtol=1e-12)
    np.testing.assert_allclose(a["llr"], mixture_llr(
        r_v - r_c, v_v + v_c, tau), rtol=1e-10)
    (g,) = GSDEngine().process_mean_trajectory(
        df, alpha=ALPHA, max_units=2 * days * per_day)
    b = g.to_arrays()
    np.testing.assert_allclose(b["z_score"], (r_v - r_c) / \
                               np.sqrt(v_v + v_c), rtol=1e-12)
    c = _bounds(sums["B"][0].astype(float), sums["Control"][0].astype(float))
    crossed = np.abs(b["z_score"]) >= c
    stop = int(crossed.argmax()) if crossed.any() else days - 1
    np.testing.assert_allclose(b["z_bound"][: stop + 1], c[: stop + 1], rtol=1e-9)
