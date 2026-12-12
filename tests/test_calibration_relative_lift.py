"""
Calibration gate for relative-lift intervals (roadmap C1.5; joins the C1.3
calibration suite when that exists).

Monte Carlo coverage of the true relative lift at nominal 95%, two-sided, with
a fixed seed so the test is deterministic. Each tolerance is about four Monte
Carlo standard errors. Grid and rationale: docs/dev/derivations/
relative-lift-intervals.md, sections 1 and 7.
"""

import math

import numpy as np
import pytest

from foe.frequentist import compute_relative_interval


def _coverage(intervals, truth):
    covered = below = above = 0
    for interval in intervals:
        low, high = interval
        if truth < low:
            below += 1
        elif truth > high:
            above += 1
        else:
            covered += 1
    n = len(intervals)
    return covered / n, below / n, above / n


def _binomial_intervals(rng, p0, lift, n, reps):
    c0 = rng.binomial(n, p0, reps)
    c1 = rng.binomial(n, p0 * (1 + lift), reps)
    out = []
    for a, b in zip(c1 / n, c0 / n):
        interval = compute_relative_interval(a, b, a * (1 - a) / n, b * (1 - b) / n)
        out.append(interval if interval is not None else (-1.0, -1.0))
    return out


@pytest.mark.parametrize(
    "p0,lift,n",
    [
        (0.03, 0.0, 5_000),
        (0.03, 0.3, 5_000),
        (0.10, 1.0, 1_000),
        (0.01, 0.3, 50_000),
    ],
)
def test_fieller_coverage_binomial(p0, lift, n):
    reps = 20_000
    cov, below, above = _coverage(
        _binomial_intervals(np.random.default_rng(1205), p0, lift, n, reps), lift
    )
    se = math.sqrt(0.95 * 0.05 / reps)
    assert abs(cov - 0.95) <= 4 * se
    tail_se = math.sqrt(0.025 * 0.975 / reps)
    assert abs(below - 0.025) <= 4 * tail_se + 0.002
    assert abs(above - 0.025) <= 4 * tail_se + 0.002


def test_fieller_coverage_low_counts():
    # About 10 conversions per arm. Fieller is slightly conservative here
    # (about 96%); the gate is that it does not undercover. Unbounded sets
    # contain the truth and count as covered.
    reps = 20_000
    cov, below, above = _coverage(
        _binomial_intervals(np.random.default_rng(1206), 0.02, 0.2, 500, reps), 0.2
    )
    se = math.sqrt(0.95 * 0.05 / reps)
    assert cov >= 0.95 - 4 * se
    assert cov <= 0.975
    assert max(below, above) <= 0.025 + 4 * math.sqrt(0.025 * 0.975 / reps)


def test_fieller_coverage_lognormal_revenue():
    # Skewed per-visitor revenue, n = 500 per arm, true lift +10%.
    reps, n, sigma = 4_000, 500, 1.2
    rng = np.random.default_rng(1207)
    shift = math.log(1.1)
    intervals = []
    for _ in range(reps):
        x0 = rng.lognormal(0.0, sigma, n)
        x1 = rng.lognormal(shift, sigma, n)
        intervals.append(
            compute_relative_interval(
                x1.mean(), x0.mean(), x1.var(ddof=1) / n, x0.var(ddof=1) / n
            )
        )
    cov, _, _ = _coverage(intervals, 0.1)
    se = math.sqrt(0.95 * 0.05 / reps)
    assert abs(cov - 0.95) <= 4 * se
