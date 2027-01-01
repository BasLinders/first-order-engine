"""
Calibration cells of the tail sample size planner (roadmap C1.12,
docs/dev/derivations/tail-sample-size.md §7).

Each cell sizes an experiment with `calculate_tail_sample_size` from the distribution's exact
skewness, then draws 20,000 null experiments of that size (both arms from the same distribution)
and runs Welch's two-sided test at alpha = 0.05: Welch's t with the Welch-Satterthwaite df, which
is the heuristic route's Welch's ANOVA for two groups (`welch_from_summaries`, checked below).

Claim, per tail: the share of experiments rejecting in that tail lies within the planner's
tolerance eps of alpha / 2, plus the excess measured while drafting (§5.3: up to 0.4 eps at
eps = 0.005), plus 4 Monte Carlo standard errors. Reference rows, not gated: the same tails at a
quarter of the planned size, where the first-order error is twice the tolerance.

Distributions with equal means in both arms: lognormal (log standard deviation 0.5, 1), Gamma
(shape 0.25) and a per-visitor zero-inflated lognormal (5% nonzero, log standard deviation 0.75).
Splits 1:4 and 1:9 (challenger : control); eps = 0.4 and 0.2 of the 0.025 tail (0.01, 0.005).
"""

import itertools
import math

import numpy as np
import pytest
from scipy.stats import t as t_dist

from _cells import EXACTLY, REFERENCE, cell_id, evaluate, seed_for
from foe.pretest import PretestEngine
from foe.stats.oneway import welch_from_summaries

pytestmark = pytest.mark.calibration

ENGINE = "tail_sample_size"
ALPHA = 0.05
REPS = 20_000
VALUES_PER_CHUNK = 4_000_000
EXCESS = 0.4  # measured excess over eps at eps = 0.005, derivation note §5.3
CONVERSION = 0.05

DISTRIBUTIONS = (("lognormal", 0.5), ("lognormal", 1.0),
                 ("gamma", 0.25), ("zi_lognormal", 0.75))
RATIOS = (4.0, 9.0)
TOLERANCES = (0.4, 0.2)
GRID = [(kind, p, ratio, tol) for (kind, p), ratio, tol in
        itertools.product(DISTRIBUTIONS, RATIOS, TOLERANCES)]


def _skewness(kind, p):
    """Exact skewness of the distribution."""
    if kind == "lognormal":
        w = math.exp(p * p)
        return (w + 2) * math.sqrt(w - 1)
    if kind == "gamma":
        return 2 / math.sqrt(p)
    raw = [CONVERSION * math.exp(j * j * p * p / 2) for j in range(4)]  # E X^j, j >= 1
    mean = raw[1]
    var = raw[2] - mean**2
    return (raw[3] - 3 * mean * raw[2] + 2 * mean**3) / var**1.5


def _arm(rng, kind, p, n):
    """Mean and sample variance of each of REPS arms of n values."""
    means = np.empty(REPS)
    variances = np.empty(REPS)
    if kind == "zi_lognormal":
        # Only the nonzero values need drawing: a binomial count per arm, then the values.
        buyers = rng.binomial(n, CONVERSION, REPS)
        arm = np.repeat(np.arange(REPS), buyers)
        values = rng.lognormal(0.0, p, buyers.sum())
        s1 = np.bincount(arm, weights=values, minlength=REPS)
        s2 = np.bincount(arm, weights=values * values, minlength=REPS)
        means[:] = s1 / n
        variances[:] = (s2 - s1 * means) / (n - 1)
        return means, variances
    batch = max(1, VALUES_PER_CHUNK // n)
    for start in range(0, REPS, batch):
        stop = min(REPS, start + batch)
        size = (stop - start, n)
        x = rng.lognormal(
            0.0, p, size) if kind == "lognormal" else rng.gamma(p, 1.0, size)
        m = x.mean(axis=1)
        means[start:stop] = m
        variances[start:stop] = ((x - m[:, None]) ** 2).sum(axis=1) / (n - 1)
    return means, variances


def _tails(rng, kind, p, n_x, n_y):
    """Shares of experiments rejecting with the challenger below and above the control."""
    mx, vx = _arm(rng, kind, p, n_x)
    my, vy = _arm(rng, kind, p, n_y)
    ex, ey = vx / n_x, vy / n_y
    t = (my - mx) / np.sqrt(ex + ey)
    df = (ex + ey) ** 2 / (ex**2 / (n_x - 1) + ey**2 / (n_y - 1))
    critical = t_dist.ppf(1 - ALPHA / 2, df)
    return float(np.mean(t < -critical)), float(np.mean(t > critical))


def _record(report, claim, kind, estimate, cid, seed, slack):
    row = evaluate(ENGINE, claim, kind, ALPHA / 2,
                   estimate, REPS, seed, cid, slack=slack)
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.mark.parametrize("kind,p,ratio,tolerance", GRID)
def test_tails_at_the_planned_size(calibration_report, kind, p, ratio, tolerance):
    plan = PretestEngine.calculate_tail_sample_size(
        2, ratio, skewness=_skewness(kind, p), tail_tolerance=tolerance)
    n_x, n_y = plan["n_control"], plan["n_per_challenger"][0]
    eps = tolerance * plan["nominal_tail"]
    grid = dict(dist=f"{kind}_{p}", ratio=ratio, tolerance=tolerance)
    for scale, claim_kind in ((1, EXACTLY), (4, REFERENCE)):
        nx, ny = max(2, n_x // scale), max(2, n_y // scale)
        sized = "planned" if scale == 1 else "quarter"
        cid = cell_id(ENGINE, "tail_rate", size=sized, **grid)
        seed = seed_for(cid)
        left, right = _tails(np.random.default_rng(seed), kind, p, nx, ny)
        for side, estimate in (("left", left), ("right", right)):
            _record(calibration_report, f"{side}_tail_rate", claim_kind, estimate,
                    f"{cid},tail={side}", seed, slack=(1 + EXCESS) * eps)


def test_welch_t_matches_the_engine_statistic():
    """The cells' Welch t is the two-group case of welch_from_summaries (F = t^2)."""
    rng = np.random.default_rng(7)
    x, y = rng.lognormal(0, 1, 40), rng.lognormal(0, 1, 160)
    ex, ey = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    t = (y.mean() - x.mean()) / math.sqrt(ex + ey)
    df = (ex + ey) ** 2 / (ex**2 / (x.size - 1) + ey**2 / (y.size - 1))
    w = welch_from_summaries([x.mean(), y.mean()], [ex, ey], [x.size - 1, y.size - 1])
    assert w.f_stat == pytest.approx(t * t, rel=1e-12)
    assert w.df2 == pytest.approx(df, rel=1e-12)
    assert w.p_value == pytest.approx(2 * t_dist.sf(abs(t), df), rel=1e-9)
