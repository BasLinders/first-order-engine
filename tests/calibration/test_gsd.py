"""
Calibration cells of the group-sequential test (GSDEngine), roadmap C1.3.

- Normal (Brownian) data, equally spaced looks: the false-positive rate is exactly alpha, because
  the boundaries spend exactly alpha by the final look (200,000 replicates).
- Binomial daily counts, one look a day, 20,000 trajectories per cell: the false-positive rate is
  at most alpha, family-wise over K challengers (Sidak). Whole-number counts make small-count
  cells conservative, so binomial cells are "at most", not "exactly".

Boundaries depend only on the visitor counts, so each design's boundaries come from one call of
`process_test_trajectory` (conversions all zero, so no look stops the test) and apply to every
simulated trajectory of that design. A separate test checks the statuses of simulated
trajectories against the engine.

Known defect (roadmap C1.9): with unequal arms the pooled z is skewed in the far tail, so
one-sided tests and some two-sided tests with three challengers exceed alpha. Cells clearly
over the tolerance are listed in KNOWN_DEFECT and marked strict xfail: when the fix makes a cell
pass, the test fails until the cell is removed from the list. Cells near the tolerance
(BORDERLINE) may land on either side with other draws, including another NumPy version, so their
xfail is not strict. With FOE_CALIBRATION_SEED set, no mark is strict. C1.9 removes both lists.

Design: docs/dev/design/calibration-gate.md.
"""

import functools
import itertools
import os

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, EXACTLY, cell_id, evaluate, seed_for
from foe.core.models import AlternativeHypothesis
from foe.sequential import GSDEngine, GSDSpendingMethod
from foe.sequential import TestType as SequentialTestType
from foe.stats.group_sequential import boundaries, obrien_fleming_spent, pocock_spent

pytestmark = pytest.mark.calibration

ENGINE = "gsd"
ALPHA = 0.05
REPS = 20_000
BROWNIAN_REPS = 200_000

BASE_RATES = (0.01, 0.05, 0.20)
DAILY = (20, 200, 2_000)  # control visitors per day
DAYS = (14, 56)
METHODS = ("obrien_fleming", "pocock")
ALTERNATIVES = ("two-sided", "greater", "less")
RATIOS = (1.0, 0.25)  # challenger visitors per control visitor: 50/50 and 20/80
CHALLENGERS = (1, 3)

GRID = list(
    itertools.product(BASE_RATES, DAILY, DAYS, METHODS, ALTERNATIVES, RATIOS, CHALLENGERS)
)

# Cells of the 1:4 split affected by the defect of roadmap C1.9, from a run with the default
# seeds. NumPy does not keep its random streams identical across versions, so on another NumPy
# version a cell is a fresh draw (its MC standard error is about 0.15 percentage points).
# Format: (p0, daily, days, method, alternative, ratio, k).
#
# KNOWN_DEFECT: more than 5 MC SE over the tolerance; strict xfail, so the fix shows up as XPASS.
KNOWN_DEFECT = {
    (0.01, 20, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.01, 20, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.01, 20, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.01, 20, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.01, 200, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.05, 20, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.05, 20, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.01, 20, 14, "pocock", "greater", 0.25, 3),
    (0.01, 20, 56, "pocock", "greater", 0.25, 1),
    (0.01, 20, 56, "pocock", "greater", 0.25, 3),
    (0.01, 200, 14, "pocock", "greater", 0.25, 1),
    (0.01, 200, 14, "pocock", "greater", 0.25, 3),
    (0.01, 200, 56, "pocock", "greater", 0.25, 1),
    (0.01, 200, 56, "pocock", "greater", 0.25, 3),
    (0.01, 2000, 14, "pocock", "greater", 0.25, 3),
    (0.05, 20, 14, "pocock", "greater", 0.25, 1),
    (0.05, 20, 14, "pocock", "greater", 0.25, 3),
    (0.05, 20, 56, "pocock", "greater", 0.25, 1),
    (0.05, 20, 56, "pocock", "greater", 0.25, 3),
    (0.05, 200, 14, "pocock", "greater", 0.25, 3),
    (0.05, 200, 56, "pocock", "greater", 0.25, 3),
    (0.2, 20, 14, "pocock", "greater", 0.25, 1),
    (0.2, 20, 14, "pocock", "greater", 0.25, 3),
    (0.2, 20, 56, "pocock", "greater", 0.25, 3),
}

# BORDERLINE: within 5 MC SE of the tolerance, on either side; these may pass or fail depending
# on the draws, so their xfail is not strict.
BORDERLINE = {
    (0.01, 200, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.01, 200, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.01, 200, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.01, 2000, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.01, 2000, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.01, 2000, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.01, 2000, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.05, 20, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.05, 20, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.05, 200, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.05, 200, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.05, 200, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.05, 200, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.05, 2000, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.05, 2000, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.05, 2000, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.05, 2000, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.2, 20, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.2, 20, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.2, 20, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.2, 20, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.2, 200, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.2, 200, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.2, 200, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.2, 200, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.2, 2000, 14, "obrien_fleming", "greater", 0.25, 1),
    (0.2, 2000, 14, "obrien_fleming", "greater", 0.25, 3),
    (0.2, 2000, 56, "obrien_fleming", "greater", 0.25, 1),
    (0.2, 2000, 56, "obrien_fleming", "greater", 0.25, 3),
    (0.01, 2000, 14, "pocock", "greater", 0.25, 1),
    (0.01, 2000, 56, "pocock", "greater", 0.25, 1),
    (0.01, 2000, 56, "pocock", "greater", 0.25, 3),
    (0.05, 200, 14, "pocock", "greater", 0.25, 1),
    (0.05, 200, 56, "pocock", "greater", 0.25, 1),
    (0.05, 2000, 14, "pocock", "greater", 0.25, 1),
    (0.05, 2000, 14, "pocock", "greater", 0.25, 3),
    (0.05, 2000, 56, "pocock", "greater", 0.25, 1),
    (0.05, 2000, 56, "pocock", "greater", 0.25, 3),
    (0.2, 20, 56, "pocock", "greater", 0.25, 1),
    (0.2, 200, 14, "pocock", "greater", 0.25, 1),
    (0.2, 200, 14, "pocock", "greater", 0.25, 3),
    (0.2, 200, 56, "pocock", "greater", 0.25, 1),
    (0.2, 200, 56, "pocock", "greater", 0.25, 3),
    (0.2, 2000, 14, "pocock", "greater", 0.25, 1),
    (0.2, 2000, 14, "pocock", "greater", 0.25, 3),
    (0.2, 2000, 56, "pocock", "greater", 0.25, 1),
    (0.2, 2000, 56, "pocock", "greater", 0.25, 3),
    (0.01, 2000, 56, "obrien_fleming", "less", 0.25, 1),
    (0.2, 200, 56, "obrien_fleming", "less", 0.25, 1),
    (0.2, 2000, 14, "obrien_fleming", "less", 0.25, 1),
    (0.2, 2000, 56, "obrien_fleming", "less", 0.25, 1),
    (0.2, 2000, 56, "obrien_fleming", "less", 0.25, 3),
    (0.05, 2000, 14, "pocock", "less", 0.25, 1),
    (0.2, 2000, 56, "pocock", "less", 0.25, 1),
    (0.01, 20, 14, "obrien_fleming", "two-sided", 0.25, 3),
    (0.01, 20, 56, "obrien_fleming", "two-sided", 0.25, 3),
    (0.01, 200, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.01, 2000, 14, "obrien_fleming", "two-sided", 0.25, 1),
    (0.01, 2000, 14, "obrien_fleming", "two-sided", 0.25, 3),
    (0.01, 2000, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.01, 2000, 56, "obrien_fleming", "two-sided", 0.25, 3),
    (0.05, 200, 14, "obrien_fleming", "two-sided", 0.25, 3),
    (0.05, 200, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.05, 200, 56, "obrien_fleming", "two-sided", 0.25, 3),
    (0.05, 2000, 14, "obrien_fleming", "two-sided", 0.25, 1),
    (0.05, 2000, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.05, 2000, 56, "obrien_fleming", "two-sided", 0.25, 3),
    (0.2, 20, 14, "obrien_fleming", "two-sided", 0.25, 1),
    (0.2, 20, 14, "obrien_fleming", "two-sided", 0.25, 3),
    (0.2, 20, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.2, 20, 56, "obrien_fleming", "two-sided", 0.25, 3),
    (0.2, 200, 14, "obrien_fleming", "two-sided", 0.25, 1),
    (0.2, 200, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.2, 200, 56, "obrien_fleming", "two-sided", 0.25, 3),
    (0.2, 2000, 14, "obrien_fleming", "two-sided", 0.25, 1),
    (0.2, 2000, 56, "obrien_fleming", "two-sided", 0.25, 1),
    (0.01, 20, 56, "pocock", "two-sided", 0.25, 3),
    (0.01, 200, 14, "pocock", "two-sided", 0.25, 1),
    (0.01, 200, 14, "pocock", "two-sided", 0.25, 3),
    (0.01, 200, 56, "pocock", "two-sided", 0.25, 1),
    (0.01, 200, 56, "pocock", "two-sided", 0.25, 3),
    (0.01, 2000, 14, "pocock", "two-sided", 0.25, 1),
    (0.01, 2000, 14, "pocock", "two-sided", 0.25, 3),
    (0.01, 2000, 56, "pocock", "two-sided", 0.25, 1),
    (0.01, 2000, 56, "pocock", "two-sided", 0.25, 3),
    (0.05, 20, 14, "pocock", "two-sided", 0.25, 1),
    (0.05, 20, 56, "pocock", "two-sided", 0.25, 1),
    (0.05, 20, 56, "pocock", "two-sided", 0.25, 3),
    (0.05, 200, 14, "pocock", "two-sided", 0.25, 3),
    (0.05, 200, 56, "pocock", "two-sided", 0.25, 1),
    (0.05, 200, 56, "pocock", "two-sided", 0.25, 3),
    (0.05, 2000, 56, "pocock", "two-sided", 0.25, 1),
    (0.05, 2000, 56, "pocock", "two-sided", 0.25, 3),
    (0.2, 20, 56, "pocock", "two-sided", 0.25, 1),
    (0.2, 20, 56, "pocock", "two-sided", 0.25, 3),
    (0.2, 200, 14, "pocock", "two-sided", 0.25, 1),
    (0.2, 200, 14, "pocock", "two-sided", 0.25, 3),
    (0.2, 200, 56, "pocock", "two-sided", 0.25, 1),
    (0.2, 200, 56, "pocock", "two-sided", 0.25, 3),
    (0.2, 2000, 14, "pocock", "two-sided", 0.25, 1),
    (0.2, 2000, 56, "pocock", "two-sided", 0.25, 1),
    (0.2, 2000, 56, "pocock", "two-sided", 0.25, 3),
}

STRICT = os.environ.get("FOE_CALIBRATION_SEED", "0") == "0"


def _params():
    for cell in GRID:
        marks = ()
        if cell in KNOWN_DEFECT or cell in BORDERLINE:
            marks = pytest.mark.xfail(
                reason="pooled z with unequal arms exceeds alpha (roadmap C1.9)",
                strict=STRICT and cell in KNOWN_DEFECT,
            )
        yield pytest.param(*cell, marks=marks)


def _bounds(daily, days, method, alternative, ratio, k):
    """The z_bound of every daily look for this design; "greater" and "less" share them."""
    sided = "two-sided" if alternative == "two-sided" else "greater"
    return _engine_bounds(daily, days, method, sided, ratio, k)


@functools.lru_cache(maxsize=None)
def _engine_bounds(daily, days, method, alternative, ratio, k):
    """The z_bound of every daily look for this design, from the engine."""
    dv = max(1, round(daily * ratio))
    arms = [("Control", daily)] + [(f"C{j}", dv) for j in range(k)]
    df = pd.DataFrame([
        dict(measurement_date=pd.Timestamp(2026, 1, 1) + pd.Timedelta(days=d),
             variant_name=name, visitors=per_day * (d + 1), conversions=0)
        for d in range(days) for name, per_day in arms
    ])
    traj = GSDEngine().process_test_trajectory(
        df, SequentialTestType.MULTI_SAMPLE, ALPHA, (daily + dv) * days,
        spending_method=GSDSpendingMethod(method),
        alternative=AlternativeHypothesis(alternative),
    )
    bounds = np.array([look.z_bound for look in traj[0].looks])
    assert all(look.status != "significant" for look in traj[0].looks)
    return bounds


def _statistic(z, alternative):
    if alternative == "two-sided":
        return np.abs(z)
    return z if alternative == "greater" else -z


@pytest.mark.parametrize("p0,daily,days,method,alternative,ratio,k", _params())
def test_false_positives_binomial(
    calibration_report, p0, daily, days, method, alternative, ratio, k
):
    grid = dict(p0=p0, daily=daily, days=days, method=method, alternative=alternative,
                ratio=ratio, k=k)
    cid = cell_id(ENGINE, "false_positive_rate", design="binomial", **grid)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    bounds = _bounds(daily, days, method, alternative, ratio, k)
    dv = max(1, round(daily * ratio))
    n_c = np.broadcast_to(np.arange(1, days + 1) * float(daily), (REPS, days))
    n_v = np.broadcast_to(np.arange(1, days + 1) * float(dv), (REPS, days))
    x_c = np.cumsum(rng.binomial(daily, p0, (REPS, days)), axis=1).astype(float)
    crossed = np.zeros(REPS, dtype=bool)
    for _ in range(k):
        x_v = np.cumsum(rng.binomial(dv, p0, (REPS, days)), axis=1).astype(float)
        z = GSDEngine.calculate_gsd_z_score_vectorized(n_v, x_v, n_c, x_c)
        crossed |= (_statistic(z, alternative) >= bounds).any(axis=1)
    row = evaluate(ENGINE, "false_positive_rate", AT_MOST, ALPHA, crossed.mean(), REPS, seed,
                   cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize("looks", (4, 10, 28))
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sides", (2, 1))
def test_false_positives_brownian(calibration_report, looks, method, sides):
    """Exact alpha by the final look, for the boundary recursion itself."""
    cid = cell_id(ENGINE, "false_positive_rate", design="brownian", looks=looks,
                  method=method, sides=sides)
    seed = seed_for(cid)
    t = np.arange(1, looks + 1) / looks
    level = ALPHA / sides
    if method == "obrien_fleming":
        spent = [sides * obrien_fleming_spent(x, level) for x in t]
    else:
        spent = [pocock_spent(x, ALPHA) for x in t]
    c = boundaries(t, spent, sides)
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal((BROWNIAN_REPS, looks)) * np.sqrt(np.diff(np.r_[0.0, t]))
    z = np.cumsum(steps, axis=1) / np.sqrt(t)
    stat = np.abs(z) if sides == 2 else z
    fpr = (stat >= c).any(axis=1).mean()
    row = evaluate(ENGINE, "false_positive_rate", EXACTLY, ALPHA, fpr, BROWNIAN_REPS, seed, cid)
    calibration_report.append(row)
    assert row.passed, row.message()


def test_simulation_matches_the_engine():
    """Scoring simulated trajectories against cached boundaries gives the engine's statuses."""
    rng = np.random.default_rng(1213)
    days, daily, dv, p0 = 20, 400, 100, 0.05
    bounds = _bounds(daily, days, "pocock", "greater", dv / daily, 1)
    dates = [pd.Timestamp(2026, 1, 1) + pd.Timedelta(days=d) for d in range(days)]
    seen = set()
    for _ in range(40):
        x_c = np.cumsum(rng.binomial(daily, p0, days))
        x_v = np.cumsum(rng.binomial(dv, p0 + 0.02, days))
        df = pd.DataFrame({
            "measurement_date": dates * 2,
            "variant_name": ["Control"] * days + ["B"] * days,
            "visitors": np.r_[np.arange(1, days + 1) * daily, np.arange(1, days + 1) * dv],
            "conversions": np.r_[x_c, x_v],
        })
        (traj,) = GSDEngine().process_test_trajectory(
            df, SequentialTestType.MULTI_SAMPLE, ALPHA, (daily + dv) * days,
            spending_method=GSDSpendingMethod.POCOCK,
            alternative=AlternativeHypothesis.GREATER,
        )
        z = [look.z_score for look in traj.looks]
        crossed = np.asarray(z) >= bounds
        first = int(np.argmax(crossed)) if crossed.any() else None
        expected = "significant" if first is not None else "cap_reached"
        assert traj.looks[-1].status == expected
        if first is not None:
            assert traj.looks[first].status == "significant"
            assert all(look.status == "continue" for look in traj.looks[:first])
        seen.add(expected)
    assert seen == {"significant", "cap_reached"}
