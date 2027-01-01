"""
Calibration cells of the group-sequential test of a mean per visitor, roadmap B2
(docs/dev/derivations/sequential-means.md, sections 4 and 7.1).

Per-visitor revenue (``_sequential_means``): 5% of visitors buy, spend lognormal or Lomax with
mean 1; a look every day on cumulative sums, one challenger, alpha = 0.05 two-sided, 10,000
trajectories a design. O'Brien-Fleming-type spending on t = units / units at the last day, with
the information from the units (n_var n_ctrl / (n_var + n_ctrl)), as ``GSDEngine`` computes
it; ``test_simulation_matches_the_engine`` checks the statistic, boundaries and statuses
against ``process_mean_trajectory``.

Claims (docs/dev/design/calibration-gate.md, section 4):

- false positives, at most alpha: under equal means, the share of trajectories in which any
  look has |z| >= c; the tails, volumes, durations and splits of test_msprt_means;
- repeated intervals, simultaneous non-coverage at most alpha: at a true lift of 10% of the mean
  (equal tails, equal arms, 200 and 2,000 visitors a day), the share of trajectories whose
  interval misses the truth at some look, for the difference (observed_diff +- c sqrt(V)) and for
  the relative lift (Fieller's interval at c).

Reference rows, recorded but not gated: each side of the false crossings, and the false-positive
rate with Pocock-type spending.

HEAVY_TAILS and NEAR_TOLERANCE as in test_msprt_means (section 7.1 of the note).
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from _sequential_means import ALPHA, BUY, STRICT, Designs, chunks, visitor_looks
from foe.core.models import AlternativeHypothesis
from foe.sequential import GSDEngine, GSDSpendingMethod
from foe.stats.group_sequential import boundaries

pytestmark = pytest.mark.calibration

ENGINE = "gsd_means"
REPS = 10_000
LIFT = 0.10

TAILS = [("lognormal", s)
          for s in ((0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (0.75, 1.5), (1.5, 0.75))]
TAILS += [("lomax", s)
           for s in ((0.2, 0.2), (0.3, 0.3), (0.4, 0.4), (0.2, 0.4), (0.4, 0.2))]
EQUAL_TAILS = [(f, s) for f, s in TAILS if s[0] == s[1]]
DAILY = (200, 2_000, 10_000)
DAYS = (14, 56)
RATIOS = (1.0, 0.25)

FP_GRID = [(f, s[0], s[1], d, days, r)
           for (f, s), d, days, r in itertools.product(TAILS, DAILY, DAYS, RATIOS)]
COVERAGE_GRID = [(f, s[0], s[1], d, days)
                 for (f, s), d, days in itertools.product(EQUAL_TAILS, (200, 2_000), DAYS)]

# Expected failures from the committed run, keyed by (claim, *cell); the estimate follows each
# key. HEAVY_TAILS: more than 5 MC standard errors over the tolerance, every one with unequal
# arms or unequal tails. NEAR_TOLERANCE: more than 1 MC SE above nominal and within 5 MC SE of
# the tolerance, which can land on either side with other draws.
HEAVY_TAILS = {
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 14, 0.25),  # 0.0808
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 14, 0.25),  # 0.2625
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 14, 1.0),  # 0.1032
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 56, 0.25),  # 0.1957
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 56, 1.0),  # 0.0887
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 14, 0.25),  # 0.1321
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 14, 1.0),  # 0.0754
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 56, 0.25),  # 0.0890
    ('false_positive_rate', 'lognormal', 1.0, 1.0, 200, 14, 0.25),  # 0.0887
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 200, 14, 1.0),  # 0.1059
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 200, 56, 1.0),  # 0.0852
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 2000, 14, 1.0),  # 0.0713
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 200, 14, 0.25),  # 0.1045
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 200, 56, 0.25),  # 0.0899
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 2000, 14, 0.25),  # 0.0763
    ('false_positive_rate', 'lomax', 0.2, 0.2, 200, 14, 0.25),  # 0.0895
    ('false_positive_rate', 'lomax', 0.2, 0.4, 200, 14, 0.25),  # 0.1409
    ('false_positive_rate', 'lomax', 0.2, 0.4, 200, 56, 0.25),  # 0.1052
    ('false_positive_rate', 'lomax', 0.2, 0.4, 2000, 14, 0.25),  # 0.0836
    ('false_positive_rate', 'lomax', 0.3, 0.3, 200, 14, 0.25),  # 0.0920
    ('false_positive_rate', 'lomax', 0.3, 0.3, 200, 56, 0.25),  # 0.0765
    ('false_positive_rate', 'lomax', 0.4, 0.4, 200, 14, 0.25),  # 0.0976
    ('false_positive_rate', 'lomax', 0.4, 0.4, 200, 56, 0.25),  # 0.0741
}
NEAR_TOLERANCE = {
    ('false_positive_rate', 'lognormal', 0.5, 0.5, 10000, 56, 1.0),  # 0.0540
    ('false_positive_rate', 'lognormal', 0.5, 0.5, 200, 14, 0.25),  # 0.0672
    ('false_positive_rate', 'lognormal', 0.5, 0.5, 200, 56, 0.25),  # 0.0596
    ('false_positive_rate', 'lognormal', 0.5, 0.5, 2000, 14, 0.25),  # 0.0553
    ('false_positive_rate', 'lognormal', 0.5, 0.5, 2000, 14, 1.0),  # 0.0527
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 14, 1.0),  # 0.0615
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 56, 0.25),  # 0.0679
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 56, 1.0),  # 0.0562
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 56, 1.0),  # 0.0616
    ('false_positive_rate', 'lognormal', 1.0, 1.0, 200, 56, 0.25),  # 0.0667
    ('false_positive_rate', 'lognormal', 1.0, 1.0, 2000, 14, 0.25),  # 0.0562
    ('false_positive_rate', 'lognormal', 1.0, 1.0, 2000, 14, 1.0),  # 0.0525
    ('false_positive_rate', 'lognormal', 1.0, 1.0, 2000, 56, 0.25),  # 0.0548
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 10000, 14, 1.0),  # 0.0613
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 10000, 56, 0.25),  # 0.0522
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 10000, 56, 1.0),  # 0.0545
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 2000, 14, 0.25),  # 0.0564
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 2000, 56, 1.0),  # 0.0633
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 10000, 14, 0.25),  # 0.0654
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 10000, 56, 0.25),  # 0.0538
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 2000, 56, 0.25),  # 0.0655
    ('false_positive_rate', 'lomax', 0.2, 0.2, 10000, 14, 0.25),  # 0.0540
    ('false_positive_rate', 'lomax', 0.2, 0.2, 10000, 56, 1.0),  # 0.0534
    ('false_positive_rate', 'lomax', 0.2, 0.2, 200, 56, 0.25),  # 0.0681
    ('false_positive_rate', 'lomax', 0.2, 0.2, 2000, 14, 0.25),  # 0.0567
    ('false_positive_rate', 'lomax', 0.2, 0.2, 2000, 14, 1.0),  # 0.0537
    ('false_positive_rate', 'lomax', 0.2, 0.2, 2000, 56, 0.25),  # 0.0562
    ('false_positive_rate', 'lomax', 0.2, 0.2, 2000, 56, 1.0),  # 0.0527
    ('false_positive_rate', 'lomax', 0.2, 0.4, 10000, 14, 0.25),  # 0.0623
    ('false_positive_rate', 'lomax', 0.2, 0.4, 10000, 14, 1.0),  # 0.0522
    ('false_positive_rate', 'lomax', 0.2, 0.4, 10000, 56, 0.25),  # 0.0573
    ('false_positive_rate', 'lomax', 0.2, 0.4, 200, 14, 1.0),  # 0.0533
    ('false_positive_rate', 'lomax', 0.2, 0.4, 200, 56, 1.0),  # 0.0565
    ('false_positive_rate', 'lomax', 0.2, 0.4, 2000, 14, 1.0),  # 0.0533
    ('false_positive_rate', 'lomax', 0.2, 0.4, 2000, 56, 0.25),  # 0.0672
    ('false_positive_rate', 'lomax', 0.2, 0.4, 2000, 56, 1.0),  # 0.0535
    ('false_positive_rate', 'lomax', 0.3, 0.3, 10000, 14, 0.25),  # 0.0558
    ('false_positive_rate', 'lomax', 0.3, 0.3, 2000, 14, 0.25),  # 0.0618
    ('false_positive_rate', 'lomax', 0.3, 0.3, 2000, 56, 1.0),  # 0.0529
    ('false_positive_rate', 'lomax', 0.4, 0.2, 10000, 14, 1.0),  # 0.0556
    ('false_positive_rate', 'lomax', 0.4, 0.2, 200, 14, 0.25),  # 0.0635
    ('false_positive_rate', 'lomax', 0.4, 0.2, 200, 56, 0.25),  # 0.0555
    ('false_positive_rate', 'lomax', 0.4, 0.2, 200, 56, 1.0),  # 0.0566
    ('false_positive_rate', 'lomax', 0.4, 0.2, 2000, 14, 1.0),  # 0.0555
    ('false_positive_rate', 'lomax', 0.4, 0.2, 2000, 56, 1.0),  # 0.0545
    ('false_positive_rate', 'lomax', 0.4, 0.4, 10000, 14, 0.25),  # 0.0572
    ('false_positive_rate', 'lomax', 0.4, 0.4, 10000, 56, 0.25),  # 0.0526
    ('false_positive_rate', 'lomax', 0.4, 0.4, 2000, 14, 0.25),  # 0.0667
    ('false_positive_rate', 'lomax', 0.4, 0.4, 2000, 56, 0.25),  # 0.0592
    ('repeated_relative_interval_noncoverage', 'lognormal', 0.5, 0.5, 2000, 56),  # 0.0526
}

DESIGNS = Designs()


def _bounds(units, control_units, method):
    """The engine's boundaries when every day is a look and the last day has t = 1."""
    info = units * control_units / (units + control_units)
    t = (units + control_units) / (units[-1] + control_units[-1])
    spent = [GSDEngine.lan_demets_alpha_spent(ALPHA, float(x), method) for x in t]
    return boundaries(info, spent, 2)


def _z(looks):
    v = looks.variance
    ok = np.isfinite(v) & (v > 0)
    return np.where(ok, looks.diff / np.sqrt(np.where(ok, v, 1.0)), 0.0)


@DESIGNS
def _null(family, s0, s1, daily, days, ratio):
    """Shares of trajectories crossing at some look: (any, positive, negative) with
    O'Brien-Fleming-type spending, and any with Pocock-type spending."""
    cid = cell_id(ENGINE, "draws", family=family, s0=s0, s1=s1, daily=daily, days=days,
                  ratio=ratio)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    hits = np.zeros(4)
    c_of = c_pocock = None
    for reps in chunks(REPS):
        looks = visitor_looks(rng, reps, days, daily, ratio, family, (s0, s1))
        if c_of is None:
            c_of = _bounds(looks.units, looks.control_units,
                           GSDSpendingMethod.OBRIEN_FLEMING)
            c_pocock = _bounds(looks.units, looks.control_units,
                               GSDSpendingMethod.POCOCK)
        z = _z(looks)
        crossed = np.abs(z) >= c_of
        any_ = crossed.any(1)
        sign = z[np.arange(reps), np.where(any_, crossed.argmax(1), 0)]
        hits += [any_.sum(), (any_ & (sign > 0)).sum(), (any_ & (sign < 0)).sum(),
                 (np.abs(z) >= c_pocock).any(1).sum()]
    return hits / REPS, seed


@DESIGNS
def _coverage(family, s0, s1, daily, days):
    """Shares of trajectories whose repeated interval misses the truth at some look: for the
    difference and for the relative lift (Fieller at c), at a true lift of 10%."""
    cid = cell_id(ENGINE, "draws", family=family, s0=s0, s1=s1, daily=daily, days=days,
                  ratio=1.0, lift=LIFT)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    theta, rho = LIFT * BUY, 1.0 + LIFT
    missed = np.zeros(2)
    c = None
    for reps in chunks(REPS):
        looks = visitor_looks(rng, reps, days, daily, 1.0, family, (s0, s1), lift=LIFT)
        if c is None:
            c = _bounds(looks.units, looks.control_units,
                        GSDSpendingMethod.OBRIEN_FLEMING)
        v = looks.variance
        diff_miss = (looks.diff - theta) ** 2 >= c * c * v
        # Fieller's set {rho : (a - rho b)^2 < c^2 (v_a + rho^2 v_b)} misses the true ratio.
        rel_miss = (looks.estimate - rho * looks.control_estimate) ** 2 >= c * c * (
            looks.variance_var + rho * rho * looks.variance_ctrl
        )
        missed += [diff_miss.any(1).sum(), rel_miss.any(1).sum()]
    return missed / REPS, seed


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="Welch's statistic is skewed with unequal arms or tails (B2 §7.1)",
            strict=STRICT,
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (B2 §7.1)", strict=False)
    return ()


def _params(claim, names, cells):
    return pytest.mark.parametrize(
        names, [pytest.param(*c, marks=_marks((claim, *c))) for c in cells]
    )


def _record(report, claim, kind, nominal, estimate, seed, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, estimate, REPS, seed, cid)
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [("_null", c) for c in FP_GRID] + [("_coverage", c) for c in COVERAGE_GRID]
    DESIGNS.precompute(jobs, selected, __name__)
    yield


@_params("false_positive_rate", "family,s0,s1,daily,days,ratio", FP_GRID)
def test_false_positives(calibration_report, family, s0, s1, daily, days, ratio):
    grid = dict(family=family, s0=s0, s1=s1, daily=daily, days=days, ratio=ratio)
    rates, seed = _null(family, s0, s1, daily, days, ratio)
    for side, rate in (("positive", rates[1]), ("negative", rates[2])):
        _record(calibration_report, "false_crossing_side", REFERENCE, ALPHA / 2, rate, seed,
                side=side, **grid)
    _record(calibration_report, "false_positive_rate_pocock", REFERENCE, ALPHA, rates[3], seed,
            **grid)
    _record(calibration_report, "false_positive_rate",
            AT_MOST, ALPHA, rates[0], seed, **grid)


@_params("repeated_interval_noncoverage", "family,s0,s1,daily,days", COVERAGE_GRID)
def test_repeated_interval_coverage(calibration_report, family, s0, s1, daily, days):
    missed, seed = _coverage(family, s0, s1, daily, days)
    grid = dict(family=family, s0=s0, s1=s1, daily=daily, days=days, lift=LIFT)
    _record(calibration_report, "repeated_relative_interval_noncoverage", AT_MOST, ALPHA,
            missed[1], seed, **grid)
    _record(calibration_report, "repeated_interval_noncoverage", AT_MOST, ALPHA, missed[0], seed,
            **grid)


def test_simulation_matches_the_engine():
    """The bulk simulation scores trajectories as process_mean_trajectory does: the same z,
    boundaries and statuses, with every day a look and the planned units at the last day."""
    rng = np.random.default_rng(1229)
    days, daily = 20, 400
    looks = visitor_looks(rng, 6, days, daily, 0.5, "lognormal", (1.0, 1.0), lift=0.4)
    c = _bounds(looks.units, looks.control_units, GSDSpendingMethod.OBRIEN_FLEMING)
    z = _z(looks)
    statuses = set()
    for r in range(6):
        rows = []
        for label, n, est, var in (
            ("Control", looks.control_units,
             looks.control_estimate[r], looks.variance_ctrl[r]),
            ("B", looks.units, looks.estimate[r], looks.variance_var[r]),
        ):
            total = est * n
            sq = var * n * (n - 1) + total * total / n
            rows += [dict(measurement_date=i, variant_name=label, units=int(n[i]), sum=total[i],
                          sum_sq=sq[i]) for i in range(days)]
        max_units = int(looks.units[-1] + looks.control_units[-1])
        (traj,) = GSDEngine().process_mean_trajectory(
            pd.DataFrame(rows), alpha=ALPHA, max_units=max_units,
            alternative=AlternativeHypothesis.TWO_SIDED,
        )
        a = traj.to_arrays()
        np.testing.assert_allclose(a["z_score"], z[r], rtol=1e-8)
        crossed = np.abs(z[r]) >= c
        stop = int(crossed.argmax()) if crossed.any() else days - 1
        np.testing.assert_allclose(a["z_bound"][: stop + 1], c[: stop + 1], rtol=1e-9)
        expected = "significant" if crossed.any() else "cap_reached"
        assert a["status"][stop] == expected
        statuses.add(expected)
    assert statuses == {"significant", "cap_reached"}
