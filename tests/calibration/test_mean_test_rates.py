"""
Calibration of the fixed-horizon test of a mean per visitor from sums (roadmap item A12;
docs/dev/design/continuous-primary.md, section 4).

Every replicate runs through ``ContinuousMetricEngine.mean_test_from_sums`` with the rule for the
route: the error rates are those of the whole procedure, the lognormality check included.

Designs: CONVERSION of the visitors buy, spend per buyer with mean 1 in every arm, so every
rejection is false. Spend per buyer is lognormal, Lomax (a generalized Pareto tail with shape xi),
gamma, or a share at one fixed price with lognormal spend for the rest, with equal or different
shapes in the arms. 10,000 or 80,000 control visitors; challengers of the same size or a quarter.

Gated: with one challenger each tail rejects at most alpha / 2; with three, any rejection at most
alpha. Where the check sends skewed spend to Welch's test and the arms differ in size or shape,
Welch's error remains, on the side of the challenger looking worse (section 4.3 of the note). On
lognormal spend of different shapes some of it remains in the about 5% of replicates the check
sends to Welch's test. OVER: cells more than 5 Monte Carlo
standard errors over the tolerance, strict expected failures. NEAR_TOLERANCE: over nominal and
within 5 of it, not strict (the convention of test_mean_comparison_rates).

The lognormal route draws DRAWS_PER_TEST generalized variables here instead of 100,000. The extra
Monte Carlo error is independent of the data and small next to a cell's own.
The designs run in FOE_CALIBRATION_WORKERS processes.
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

import foe.continuous.lognormal as lognormal
from _cells import AT_MOST, cell_id, evaluate, seed_for
from foe.continuous import ContinuousMetricEngine
from foe.core.models import MeanSums

pytestmark = pytest.mark.calibration

ENGINE = "mean_test_from_sums"
ALPHA = 0.05
REPS = 10_000
DRAWS_PER_TEST = 2_000
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
STRICT = "FOE_CALIBRATION_SEED" not in os.environ
CONVERSION = 0.05
SPENDS = {  # control's shape, challengers' shape
    "lognormal": ((1.0, 1.0), (1.5, 1.5), (0.75, 1.5)),
    "lomax": ((0.3, 0.3), (0.2, 0.4)),
    "gamma": ((2.0, 2.0), (2.0, 0.7)),
    "price": ((1.0, 1.0),),
}
DESIGNS = [(kind, shapes, n, ratio, 1) for kind, pairs in SPENDS.items()
           for shapes, n, ratio in itertools.product(pairs, (10_000, 80_000), (0.25, 1.0))]
FAMILIES = [(kind, pairs[0], 10_000, ratio, 3) for kind, pairs in SPENDS.items()
            for ratio in (0.25, 1.0)]
OVER = {
    ("below", "lomax", (0.3, 0.3), 10_000, 0.25, 1),
    ("below", "lomax", (0.2, 0.4), 10_000, 0.25, 1),
    ("below", "lomax", (0.2, 0.4), 10_000, 1.0, 1),
    ("below", "lomax", (0.2, 0.4), 80_000, 0.25, 1),
    ("below", "gamma", (2.0, 0.7), 10_000, 0.25, 1),
    ("below", "price", (1.0, 1.0), 10_000, 0.25, 1),
    ("any", "price", (1.0, 1.0), 10_000, 0.25, 3),
}
NEAR_TOLERANCE = {
    ("below", "lognormal", (0.75, 1.5), 10_000, 0.25, 1),
    ("below", "lognormal", (0.75, 1.5), 10_000, 1.0, 1),
    ("below", "lomax", (0.3, 0.3), 80_000, 0.25, 1),
    ("below", "lomax", (0.2, 0.4), 80_000, 1.0, 1),
    ("below", "gamma", (2.0, 2.0), 10_000, 0.25, 1),
    ("below", "price", (1.0, 1.0), 80_000, 0.25, 1),
    ("any", "lomax", (0.3, 0.3), 10_000, 0.25, 3),
}


def _spend(rng, kind, shape, n):
    """n totals per buyer with mean 1."""
    if kind == "lognormal":
        return rng.lognormal(-shape ** 2 / 2, shape, n)
    if kind == "lomax":
        return (1 - shape) / shape * ((1 - rng.random(n)) ** -shape - 1)
    if kind == "gamma":
        return rng.gamma(shape, 1 / shape, n)
    rest = (1 - 0.3 * 0.8) / 0.7
    return np.where(rng.random(n) < 0.3, 0.8, rest * rng.lognormal(-shape ** 2 / 2, shape, n))


def _sums(rng, label, kind, shape, n):
    k = rng.binomial(n, CONVERSION)
    x = _spend(rng, kind, shape, k)
    logs = np.log(x)
    sq = logs * logs
    return MeanSums(label=label, units=n, positive_units=k, sum=x.sum(), sum_sq=(x * x).sum(),
                    sum_log=logs.sum(), sum_log_sq=sq.sum(), sum_log_cube=(sq * logs).sum(),
                    sum_log_fourth=(sq * sq).sum())


def _simulate(design):
    kind, (s0, s1), n, ratio, challengers = design
    rng = np.random.default_rng(seed_for(cell_id(ENGINE, "design", design=design)))
    below = above = any_ = passed = 0
    full, lognormal.DRAWS = lognormal.DRAWS, DRAWS_PER_TEST
    try:
        for _ in range(REPS):
            sums = [_sums(rng, "control", kind, s0, n)] + [
                _sums(rng, f"c{i}", kind, s1, int(n * ratio)) for i in range(challengers)]
            found = ContinuousMetricEngine.mean_test_from_sums(sums, alpha=ALPHA)
            below += found[0].is_significant and found[0].ci_diff[1] <= 0
            above += found[0].is_significant and found[0].ci_diff[0] >= 0
            any_ += any(r.is_significant for r in found)
            passed += found[0].route == "lognormal"
    finally:
        lognormal.DRAWS = full
    return {"below": below / REPS, "above": above / REPS, "any": any_ / REPS,
            "lognormal": passed / REPS}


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
        designs.sort(key=lambda d: -d[2] * (1 + d[3] * d[4]))
        with ProcessPoolExecutor(WORKERS) as pool:
            _RESULTS.update(zip(designs, pool.map(_simulate, designs)))
    yield


def _marks(key):
    if key in OVER or key in NEAR_TOLERANCE:
        return [pytest.mark.xfail(strict=STRICT and key in OVER,
                                  reason="Welch's test on skewed spend, arms unequal in size or shape")]
    return []


def _params():
    for design, claim in [*itertools.product(DESIGNS, ("below", "above")),
                          *itertools.product(FAMILIES, ("any",))]:
        key = (claim, *design)
        yield pytest.param(design, claim, id="-".join(map(str, key)), marks=_marks(key))


@pytest.mark.parametrize("design, claim", _params())
def test_false_positives(calibration_report, design, claim):
    kind, shapes, n, ratio, challengers = design
    name, nominal = (("familywise_error", ALPHA) if claim == "any"
                     else (f"tail_{claim}", ALPHA / 2))
    grid = dict(kind=kind, shapes=shapes, n=n, ratio=ratio, challengers=challengers)
    cid = cell_id(ENGINE, name, **grid)
    row = evaluate(ENGINE, name, AT_MOST, nominal, _design(
        design)[claim], REPS, seed_for(cid), cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize("design", DESIGNS, ids=str)
def test_the_check_tells_the_shapes_apart(design):
    """The lognormal route on lognormal spend in about 95% of replicates (the check's level),
    and rarely on the other shapes at these sizes."""
    share = _design(design)["lognormal"]
    assert 0.90 <= share <= 0.97 if design[0] == "lognormal" else share <= 0.05
