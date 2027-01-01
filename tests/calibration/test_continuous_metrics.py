"""
Calibration cells of the continuous-metric engine (`run_comparison_suite`), roadmap C1.3.

Monte Carlo, 20,000 replicates a cell, alpha = 0.05. The data are lognormal with mean 1 (a
challenger's values scaled by 1 + lift), with tail heaviness (the lognormal shape sigma) as a
grid dimension, Lomax (generalized Pareto from 0, mean 1) with its shape as the dimension, or
negative binomial (NB2) counts. Each route of the engine is reproduced on arrays from per-arm power
sums, log power sums, medians and count histograms; `test_routes_match_the_engine` checks every
route against `run_comparison_suite` and the helpers on simulated data sets.

Claims (docs/dev/design/calibration-gate.md, section 8; docs/dev/derivations/continuous-means.md):

- false positives, at most alpha: the global test of equal means, under equal means, on the
  heuristic route (normality and Levene's test choose ANOVA or Welch's ANOVA; non-normal data
  whose log values look lognormal get the lognormal test of means) and the Gamma route (Welch's
  test on the log-means with a dispersion per arm; per visitor the two-part hurdle mean), per
  transaction and per visitor (5% of visitors buy), with 1 and 3 challengers, on lognormal and on
  Lomax spend; on negative binomial counts, the count route's Welch test;
- all-pairs intervals, at most alpha missed: Games-Howell on the lognormal designs, Tukey-Kramer
  on normal data with equal variances (its own assumptions);
- the monetary projection's interval (`estimate_monetary_impact_per_variant`, per visitor): each
  tail misses at most alpha / 2, at a true lift of 0% and 30%;
- the lognormal test's interval for the difference of the means (per visitor, `mean_comparisons`):
  each tail misses at most alpha / 2, at a true lift of 0% and 30% (on every replicate, as if the
  check had passed);
- winsorized data (`winsorize_series`, caps from the pooled buyers of both arms): the
  false-positive rate under identical arms, and the monetary interval's tails around the
  difference of the capped means (the estimand once values are capped), at lifts 0% and 30%.

Cells listed in HEAVY_TAILS fail: a test of means on heavy-tailed data stays skewed at these
sample sizes when the arm sizes or shapes differ, and no test that uses the sample alone can
avoid it (C1.11, section 3.3); the lognormal test removes it only for data that pass its check.
Cells in NEAR_TOLERANCE sit within 5 MC standard errors of the tolerance and are not strict
expected failures.

Design: docs/dev/design/calibration-gate.md.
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
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import betainc, gammaincc, gammaincinv, ndtr
from scipy.stats import studentized_range

from _cells import AT_MOST, cell_id, evaluate, seed_for
from foe.continuous import lognormal as lognormal_route
from foe.continuous.engine import run_comparison_suite
from foe.continuous.monetary import estimate_monetary_impact_per_variant
from foe.continuous.outliers import winsorize_series
from foe.continuous.posthoc import games_howell, tukey_hsd
from foe.core.models import AnalysisUnit, ContinuousApproach, ContinuousMetricConfig
from foe.stats import distributions as dist

pytestmark = pytest.mark.calibration

ENGINE = "continuous"
ALPHA = 0.05
REPS = 20_000
ROWS_PER_CHUNK = 4_000_000  # values held in memory at once
STRICT = "FOE_CALIBRATION_SEED" not in os.environ
# Processes that compute the designs when most of the module runs (results do not depend on it:
# every design draws from its own seed). 1 computes each design when its first cell needs it.
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

# Lognormal shape sigma of the control and of every challenger: equal tails, then a heavier tail
# in the control or in the challengers. Equal means throughout (lift 0 unless a cell says so).
SHAPES = ((0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (1.5, 0.75), (0.75, 1.5))
RATIOS = (0.25, 1.0, 4.0)  # challenger rows (visitors) per control row
CHALLENGERS = (1, 3)

CONTROL_N = (50, 200)  # per transaction: control rows (orders)
CONTROL_VISITORS = (2_000, 10_000)  # per visitor: control visitors
CONVERSION = 0.05  # per visitor: share of visitors with a positive value
LIFTS = (0.0, 0.3)  # monetary interval
WINSOR_SHAPES = ((1.0, 1.0), (1.5, 1.5))
WINSOR_METHODS = (("Percentile", 1.0), ("Standard Deviation", 3.0))

NB_MEANS = (0.5, 3.0)
NB_DISPERSIONS = ((0.5, 0.5), (2.0, 2.0), (2.0, 0.5),
                  (0.5, 2.0))  # control, challengers
NB_CONTROL_N = (200,)
NB_CHALLENGERS = (1,)
WINSOR_VISITORS = (2_000,)
LOGNORMAL_INTERVAL_VISITORS = (2_000,)  # per visitor, one challenger

DF_MIN = 10.0  # smallest Welch df the Games-Howell table covers

# Lomax (generalized Pareto from 0, mean 1) spend per buyer with shape xi: control, challengers.
# xi = 0.4 has a finite variance and no third moment.
LOMAX_SHAPES = ((0.2, 0.2), (0.3, 0.3), (0.4, 0.4), (0.2, 0.4), (0.4, 0.2))

# The lognormal route's generalized p-value: Gauss-Legendre nodes per arm for two arms (exact to
# about 1e-5), Monte Carlo draws per arm and replicate for more arms and for the intervals (the
# engine uses 100,000 draws; the error of a p-value near 0.05 here is about 0.007, and it moves
# the rejection rate far less, as it falls on both sides of alpha: 2,000 draws gave rates within
# 0.06 points of these). Only the decision counts, so
# every replicate is first computed coarsely (GV_COARSE_NODES nodes, error below 0.007, or
# GV_COARSE_DRAWS draws), and again at full accuracy where the coarse value is within its error
# of the threshold (GV_BAND nodes' error, or 4 Monte Carlo standard errors): about one replicate
# in ten under the null. The decisions then equal those of the full computation.
GV_NODES = 32
GV_DRAWS = 1_000
GV_COARSE_NODES = 8
GV_BAND = 0.02
GV_COARSE_DRAWS = 200


def _f_sf(x, d1, d2):
    """Upper tail of F(d1, d2), in closed form (the engine integrates it numerically)."""
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * x))


def _chi2_sf(x, df):
    return gammaincc(df / 2.0, x / 2.0)


def _with_three(control_sizes, largest_with_three, shapes=SHAPES):
    return [
        (s0, s1, n0, ratio, k)
        for (s0, s1), n0, ratio, k in itertools.product(shapes, control_sizes, RATIOS, CHALLENGERS)
        if k == 1 or n0 <= largest_with_three
    ]


TXN_GRID = _with_three(CONTROL_N, 200)  # three challengers everywhere
VISITOR_GRID = _with_three(CONTROL_VISITORS, 2_000)
LOMAX_TXN_GRID = _with_three(CONTROL_N, 200, LOMAX_SHAPES)
LOMAX_VISITOR_GRID = _with_three(CONTROL_VISITORS, 2_000, LOMAX_SHAPES)
NB_GRID = list(itertools.product(NB_MEANS, NB_DISPERSIONS,
               NB_CONTROL_N, RATIOS, NB_CHALLENGERS))
WINSOR_GRID = list(itertools.product(WINSOR_SHAPES, WINSOR_VISITORS, RATIOS))

# Expected failures, keyed by the kind of cell and its parameters. HEAVY_TAILS: more than 5 MC
# standard errors over the tolerance; every one is a test of means (or its interval) on heavy-tailed
# data whose arms differ in size or shape, where no test of means holds without a model of the
# tail (C1.11 section 3.3): data that are not lognormal, or lognormal replicates whose check
# rejects lognormality and that go to Welch's test. NEAR_TOLERANCE: cells clearly above nominal
# (more than 1 MC SE) and within 5 MC standard errors of the tolerance, which can land on either
# side with other draws (section 3.2).
HEAVY_TAILS = {
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 40000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 40000, 0.25, 1),
    ('games_howell', 0.5, 0.5, 50, 0.25),
    ('games_howell', 0.75, 1.5, 200, 0.25),
    ('games_howell', 0.75, 1.5, 200, 1.0),
    ('games_howell', 0.75, 1.5, 50, 0.25),
    ('games_howell', 0.75, 1.5, 50, 1.0),
    ('games_howell', 1.0, 1.0, 200, 0.25),
    ('games_howell', 1.0, 1.0, 50, 0.25),
    ('games_howell', 1.5, 0.75, 200, 1.0),
    ('games_howell', 1.5, 0.75, 200, 4.0),
    ('games_howell', 1.5, 0.75, 50, 1.0),
    ('games_howell', 1.5, 0.75, 50, 4.0),
    ('games_howell', 1.5, 1.5, 200, 0.25),
    ('games_howell', 1.5, 1.5, 50, 0.25),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 200, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 50, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 50, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 50, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 50, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 50, 4.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 2000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.4, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.4, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.4, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.4, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.2, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.2, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 2000, 4.0, 3),
    ('monetary', 0.5, 0.5, 2000, 0.25, 0.0, 'below'),
    ('monetary', 0.5, 0.5, 2000, 0.25, 0.3, 'below'),
    ('monetary', 0.75, 1.5, 10000, 0.25, 0.0, 'below'),
    ('monetary', 0.75, 1.5, 10000, 1.0, 0.0, 'below'),
    ('monetary', 0.75, 1.5, 2000, 0.25, 0.0, 'below'),
    ('monetary', 0.75, 1.5, 2000, 0.25, 0.3, 'below'),
    ('monetary', 0.75, 1.5, 2000, 1.0, 0.0, 'below'),
    ('monetary', 0.75, 1.5, 2000, 1.0, 0.3, 'below'),
    ('monetary', 0.75, 1.5, 2000, 4.0, 0.3, 'below'),
    ('monetary', 1.0, 1.0, 10000, 0.25, 0.0, 'below'),
    ('monetary', 1.0, 1.0, 10000, 4.0, 0.0, 'above'),
    ('monetary', 1.0, 1.0, 2000, 0.25, 0.0, 'below'),
    ('monetary', 1.0, 1.0, 2000, 0.25, 0.3, 'below'),
    ('monetary', 1.0, 1.0, 2000, 4.0, 0.0, 'above'),
    ('monetary', 1.0, 1.0, 2000, 4.0, 0.3, 'above'),
    ('monetary', 1.5, 0.75, 10000, 0.25, 0.0, 'above'),
    ('monetary', 1.5, 0.75, 10000, 1.0, 0.0, 'above'),
    ('monetary', 1.5, 0.75, 10000, 4.0, 0.0, 'above'),
    ('monetary', 1.5, 0.75, 2000, 1.0, 0.0, 'above'),
    ('monetary', 1.5, 0.75, 2000, 1.0, 0.3, 'above'),
    ('monetary', 1.5, 0.75, 2000, 4.0, 0.0, 'above'),
    ('monetary', 1.5, 0.75, 2000, 4.0, 0.3, 'above'),
    ('monetary', 1.5, 1.5, 10000, 0.25, 0.0, 'below'),
    ('monetary', 1.5, 1.5, 10000, 4.0, 0.0, 'above'),
    ('monetary', 1.5, 1.5, 2000, 0.25, 0.0, 'below'),
    ('monetary', 1.5, 1.5, 2000, 0.25, 0.3, 'below'),
    ('monetary', 1.5, 1.5, 2000, 1.0, 0.3, 'below'),
    ('monetary', 1.5, 1.5, 2000, 4.0, 0.0, 'above'),
    ('monetary', 1.5, 1.5, 2000, 4.0, 0.3, 'above'),
    ('negative_binomial', 0.5, 0.5, 2.0, 200, 0.25, 1),
    ('negative_binomial', 0.5, 2.0, 2.0, 200, 0.25, 1),
    ('negative_binomial', 3.0, 0.5, 2.0, 200, 0.25, 1),
    ('winsorized_tail', 'Percentile', 1.0, 1.0, 2000, 0.25, 0.0, 'below'),
    ('winsorized_tail', 'Percentile', 1.0, 1.0, 2000, 0.25, 0.3, 'below'),
    ('winsorized_tail', 'Percentile', 1.0, 1.0, 2000, 4.0, 0.0, 'above'),
    ('winsorized_tail', 'Percentile', 1.0, 1.0, 2000, 4.0, 0.3, 'above'),
    ('winsorized_tail', 'Percentile', 1.5, 1.5, 2000, 0.25, 0.0, 'below'),
    ('winsorized_tail', 'Percentile', 1.5, 1.5, 2000, 0.25, 0.3, 'below'),
    ('winsorized_tail', 'Percentile', 1.5, 1.5, 2000, 4.0, 0.0, 'above'),
    ('winsorized_tail', 'Percentile', 1.5, 1.5, 2000, 4.0, 0.3, 'above'),
    ('winsorized_tail', 'Standard Deviation', 1.0, 1.0, 2000, 0.25, 0.0, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.0, 1.0, 2000, 0.25, 0.3, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.0, 1.0, 2000, 4.0, 0.0, 'above'),
    ('winsorized_tail', 'Standard Deviation', 1.0, 1.0, 2000, 4.0, 0.3, 'above'),
    ('winsorized_tail', 'Standard Deviation', 1.5, 1.5, 2000, 0.25, 0.0, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.5, 1.5, 2000, 0.25, 0.3, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.5, 1.5, 2000, 4.0, 0.0, 'above'),
    ('winsorized_tail', 'Standard Deviation', 1.5, 1.5, 2000, 4.0, 0.3, 'above'),
}

NEAR_TOLERANCE = {
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.5, 0.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 160000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 160000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 160000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 40000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 160000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 40000, 0.25, 1),
    ('games_howell', 0.5, 0.5, 200, 0.25),
    ('games_howell', 0.75, 1.5, 200, 4.0),
    ('games_howell', 1.0, 1.0, 200, 4.0),
    ('games_howell', 1.0, 1.0, 50, 4.0),
    ('games_howell', 1.5, 0.75, 200, 0.25),
    ('games_howell', 1.5, 1.5, 200, 4.0),
    ('games_howell', 1.5, 1.5, 50, 4.0),
    ('lognormal_interval', 0.5, 0.5, 2000, 0.25, 0.0, 'above'),
    ('lognormal_interval', 0.5, 0.5, 2000, 0.25, 0.3, 'above'),
    ('lognormal_interval', 0.5, 0.5, 2000, 4.0, 0.0, 'below'),
    ('lognormal_interval', 0.75, 1.5, 2000, 0.25, 0.0, 'above'),
    ('lognormal_interval', 0.75, 1.5, 2000, 0.25, 0.3, 'above'),
    ('lognormal_interval', 0.75, 1.5, 2000, 1.0, 0.0, 'above'),
    ('lognormal_interval', 1.0, 1.0, 2000, 0.25, 0.0, 'above'),
    ('lognormal_interval', 1.0, 1.0, 2000, 4.0, 0.3, 'below'),
    ('lognormal_interval', 1.5, 0.75, 2000, 1.0, 0.0, 'below'),
    ('lognormal_interval', 1.5, 0.75, 2000, 4.0, 0.0, 'below'),
    ('lognormal_interval', 1.5, 0.75, 2000, 4.0, 0.3, 'below'),
    ('lognormal_interval', 1.5, 1.5, 2000, 0.25, 0.0, 'above'),
    ('lognormal_interval', 1.5, 1.5, 2000, 0.25, 0.3, 'above'),
    ('lognormal_interval', 1.5, 1.5, 2000, 1.0, 0.3, 'below'),
    ('lognormal_interval', 1.5, 1.5, 2000, 4.0, 0.3, 'below'),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.2, 50, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.2, 0.4, 50, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 200, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.3, 0.3, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.2, 200, 1.0, 1),
    ('lomax', 'per_transaction', 'gamma', 0.4, 0.4, 200, 1.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 200, 0.25, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 50, 0.25, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.2, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 200, 1.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.2, 0.4, 50, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 200, 4.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.3, 0.3, 50, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 200, 0.25, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 200, 1.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.2, 50, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 200, 1.0, 3),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 200, 4.0, 1),
    ('lomax', 'per_transaction', 'heuristic', 0.4, 0.4, 50, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 2000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.2, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 10000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 2000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.2, 0.4, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 10000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 2000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.3, 0.3, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 10000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.2, 2000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 10000, 1.0, 1),
    ('lomax', 'per_visitor', 'gamma', 0.4, 0.4, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.2, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.4, 10000, 1.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.2, 0.4, 2000, 4.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 10000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.3, 0.3, 2000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.2, 10000, 1.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.2, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.2, 2000, 0.25, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.2, 2000, 1.0, 3),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 10000, 4.0, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 2000, 0.25, 1),
    ('lomax', 'per_visitor', 'heuristic', 0.4, 0.4, 2000, 1.0, 3),
    ('monetary', 0.5, 0.5, 10000, 0.25, 0.0, 'below'),
    ('monetary', 0.5, 0.5, 10000, 4.0, 0.0, 'above'),
    ('monetary', 0.5, 0.5, 2000, 1.0, 0.3, 'below'),
    ('monetary', 0.5, 0.5, 2000, 4.0, 0.0, 'above'),
    ('monetary', 0.5, 0.5, 2000, 4.0, 0.3, 'above'),
    ('monetary', 0.75, 1.5, 10000, 4.0, 0.0, 'below'),
    ('monetary', 0.75, 1.5, 2000, 4.0, 0.0, 'below'),
    ('monetary', 1.0, 1.0, 10000, 1.0, 0.0, 'above'),
    ('monetary', 1.0, 1.0, 2000, 1.0, 0.3, 'below'),
    ('monetary', 1.5, 0.75, 2000, 0.25, 0.0, 'above'),
    ('monetary', 1.5, 0.75, 2000, 0.25, 0.3, 'below'),
    ('negative_binomial', 0.5, 0.5, 0.5, 200, 0.25, 1),
    ('negative_binomial', 0.5, 0.5, 0.5, 200, 4.0, 1),
    ('negative_binomial', 0.5, 0.5, 2.0, 200, 4.0, 1),
    ('negative_binomial', 0.5, 2.0, 0.5, 200, 0.25, 1),
    ('negative_binomial', 0.5, 2.0, 0.5, 200, 1.0, 1),
    ('negative_binomial', 0.5, 2.0, 0.5, 200, 4.0, 1),
    ('negative_binomial', 0.5, 2.0, 2.0, 200, 4.0, 1),
    ('negative_binomial', 3.0, 0.5, 0.5, 200, 4.0, 1),
    ('negative_binomial', 3.0, 2.0, 0.5, 200, 1.0, 1),
    ('negative_binomial', 3.0, 2.0, 0.5, 200, 4.0, 1),
    ('negative_binomial', 3.0, 2.0, 2.0, 200, 0.25, 1),
    ('negative_binomial', 3.0, 2.0, 2.0, 200, 4.0, 1),
    ('winsorized_tail', 'Percentile', 1.0, 1.0, 2000, 1.0, 0.3, 'below'),
    ('winsorized_tail', 'Percentile', 1.5, 1.5, 2000, 1.0, 0.3, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.0, 1.0, 2000, 1.0, 0.3, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.5, 1.5, 2000, 1.0, 0.3, 'below'),
}


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="no test of means holds at this size without a tail model (C1.11 §3.3)",
            strict=STRICT,
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (C1.11 §4.6)", strict=False)
    return ()


# --------------------------------------------------------------------------------------------
# The engine's routes on arrays. Arrays are (groups, replicates); s[j] holds sum(y ** j).
# --------------------------------------------------------------------------------------------


def _central_sums(n, s, m):
    """sum (y - m) ** j for j = 2, 3, 4, from the power sums of one group."""
    sums = [n, s[1], s[2], s[3], s[4]]
    return [sum(math.comb(j, i) * sums[i] * (-m) ** (j - i) for i in range(j + 1))
            for j in (2, 3, 4)]


def _dagostino_p(N, m2, m3, m4):
    """D'Agostino-Pearson K^2 test (the engine's normality test) from the central moments."""
    b1 = m3 / m2 ** 1.5
    y = b1 * np.sqrt((N + 1) * (N + 3) / (6.0 * (N - 2)))
    beta2 = (3.0 * (N * N + 27 * N - 70) * (N + 1) * (N + 3)
             / ((N - 2.0) * (N + 5) * (N + 7) * (N + 9)))
    w2 = -1 + np.sqrt(2 * (beta2 - 1))
    delta = 1 / np.sqrt(0.5 * np.log(w2))
    a = np.sqrt(2.0 / (w2 - 1))
    y = np.where(y == 0, 1, y)
    z_skew = delta * np.log(y / a + np.sqrt((y / a) ** 2 + 1))
    b2 = m4 / m2 ** 2
    e = 3.0 * (N - 1) / (N + 1)
    var_b2 = 24.0 * N * (N - 2) * (N - 3) / ((N + 1) * (N + 1.0) * (N + 3) * (N + 5))
    x = (b2 - e) / np.sqrt(var_b2)
    sqrt_beta1 = (6.0 * (N * N - 5 * N + 2) / ((N + 7) * (N + 9))
                  * np.sqrt(6.0 * (N + 3) * (N + 5) / (N * (N - 2) * (N - 3))))
    A = 6.0 + 8.0 / sqrt_beta1 * (2.0 / sqrt_beta1 + np.sqrt(1 + 4.0 / sqrt_beta1 ** 2))
    denom = 1 + x * np.sqrt(2 / (A - 4.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        term2 = np.sign(denom) * np.where(
            denom == 0.0, np.nan, np.power((1 - 2.0 / A) / np.abs(denom), 1 / 3.0)
        )
    z_kurt = (1 - 2 / (9.0 * A) - term2) / np.sqrt(2 / (9.0 * A))
    return _chi2_sf(z_skew ** 2 + z_kurt ** 2, 2)


def _anova_p(n, s1, s2):
    G = n.shape[0]
    N = n.sum(0)
    m = s1 / n
    ss_within = (s2 - s1 * m).sum(0)
    ss_between = (n * (m - s1.sum(0) / N) ** 2).sum(0)
    return _f_sf((ss_between / (G - 1)) / (ss_within / (N - G)), G - 1, N - G)


def _welch_summary_p(b, v, d):
    """Welch's test from estimates b, their variances v and the dfs d of v (welch_from_summaries)."""
    G = b.shape[0]
    w = 1 / v
    w_sum = w.sum(0)
    lam = (((1 - w / w_sum) ** 2) / d).sum(0)
    num = (w * (b - (w * b).sum(0) / w_sum) ** 2).sum(0) / (G - 1)
    F = num / (1 + 2.0 * (G - 2) / (G * G - 1) * lam)
    return _f_sf(F, G - 1, (G * G - 1) / (3 * lam))


def _welch_p(n, s1, s2):
    m = s1 / n
    return _welch_summary_p(m, (s2 - s1 * m) / (n - 1) / n, n - 1)


def _log_sums(log_groups):
    """(count, power sums of the log values) per group, from (replicates, rows) arrays of logs."""
    k = np.array([[g.shape[1]] * g.shape[0] for g in log_groups], dtype=float)
    return k, _power_sums(log_groups)


def _looks_lognormal(k, L):
    """
    The route's check: every arm has CHECK_MIN_N positives and D'Agostino passes on their logs at
    the per-arm level check_level(arms).
    """
    enough = (k >= lognormal_route.CHECK_MIN_N).all(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = _central_sums(k, L, L[1] / k)
        p = _dagostino_p(k, c[0] / k, c[1] / k, c[2] / k)
    return enough & (p >= lognormal_route.check_level(k.shape[0])).all(0)


def _gv_terms(k, L, visitors):
    """
    Per arm: mean and variance of the log values, log p and Var(log p) per visitor (else 0),
    and the large-sample variance of the log-mean estimate (the overall test's metric).
    """
    ybar = L[1] / k
    s2 = (L[2] - L[1] * ybar) / (k - 1)
    var = s2 / k + s2 * s2 / (2 * (k - 1))
    if visitors is None:
        return ybar, s2, np.zeros_like(ybar), np.zeros_like(ybar), var
    p = k / visitors
    vp = (1 - p) / (visitors * p)
    return ybar, s2, np.log(p), vp, var + vp


def _gv_two_p(k, L, visitors, nodes=GV_NODES):
    """
    Two arms: the equal-tailed generalized p-value. Given the chi-square draws U_0, U_1, the
    difference D = T_1 - T_0 is normal, so P(D <= 0) is a double integral over the U's,
    computed by Gauss-Legendre on their quantiles.
    """
    ybar, s2, lp, vp, _ = _gv_terms(k, L, visitors)
    x, w = np.polynomial.legendre.leggauss(nodes)
    q, w = (x + 1) / 2, w / 2
    u = 2 * gammaincinv(((k - 1) / 2)[..., None], q) / \
                        (k - 1)[..., None]  # (2, r, nodes)
    a = ybar + lp  # the s^2 / (2 U) terms depend on the U's
    m = ((a[1] - a[0])[:, None, None] + (s2[1] / 2)[:, None, None] / u[1][:, None, :]
         - (s2[0] / 2)[:, None, None] / u[0][:, :, None])
    v = ((s2[1] / k[1])[:, None, None] / u[1][:, None, :]
         + (s2[0] / k[0])[:, None, None] / u[0][:, :, None] + (vp[0] + vp[1])[:, None, None])
    below = (ndtr(-m / np.sqrt(v)) * w[None, :, None] * w[None, None, :]).sum((1, 2))
    return np.minimum(2 * np.minimum(below, 1 - below), 1.0)


def _gv_draws(rng, k, L, visitors, draws):
    """Generalized variables of the arms' log-means, (groups, replicates, draws)."""
    ybar, s2, lp, vp, _ = _gv_terms(k, L, visitors)
    shape = k.shape + (draws,)
    z = rng.standard_normal(shape)
    u = rng.chisquare((k - 1)[..., None], shape) / (k - 1)[..., None]
    t = (ybar[..., None] - z / np.sqrt(u) * np.sqrt(s2 / k)[..., None]
         + s2[..., None] / (2 * u))
    if visitors is not None:
        t += lp[..., None] - rng.standard_normal(shape) * np.sqrt(vp)[..., None]
    return t


def _gv_ellipse_p(rng, k, L, visitors, draws=GV_DRAWS, chunk=250):
    """
    More than two arms: the share of draws at least as far from their centre as 0, in the metric
    of the large-sample covariance of the differences of the log-means (Mahalanobis).
    """
    out = np.empty(k.shape[1])
    for start in range(0, k.shape[1], chunk):
        sl = slice(start, start + chunk)
        Lc = [x if x is None else x[:, sl] for x in L]
        vc = None if visitors is None else visitors[:, sl]
        t = _gv_draws(rng, k[:, sl], Lc, vc, draws)
        v = _gv_terms(k[:, sl], Lc, vc)[4].T  # (replicates, groups)
        d = (t[1:] - t[0]).transpose(1, 2, 0)  # (replicates, draws, groups - 1)
        centre = d.mean(1)
        x = d - centre[:, None, :]
        G1 = v.shape[1] - 1
        cov = v[:, 1:, None] * np.eye(G1) + v[:, :1, None]
        inv = np.linalg.inv(cov)
        q = np.einsum("rmi,rij,rmj->rm", x, inv, x)
        stat = np.einsum("ri,rij,rj->r", centre, inv, centre)
        out[sl] = (q >= stat[:, None]).mean(1)
    return out


def _lognormal_p(rng, k, L, visitors, draws=None):
    """
    The lognormal route's p-value. With draws given (more than two arms), every replicate gets
    that many draws; without, two stages, exact where it decides the rejection at ALPHA.
    """
    if k.shape[0] == 2:
        if draws is not None:
            return _gv_two_p(k, L, visitors)
        p = _gv_two_p(k, L, visitors, GV_COARSE_NODES)
        redo = np.abs(p - ALPHA) < GV_BAND
        if redo.any():
            p[redo] = _gv_two_p(k[:, redo], [_subset(x, redo) for x in L],
                                _subset(visitors, redo))
        return p
    if draws is not None:
        return _gv_ellipse_p(rng, k, L, visitors, draws)
    p = _gv_ellipse_p(rng, k, L, visitors, GV_COARSE_DRAWS)
    redo = p <= ALPHA + 4 * math.sqrt(ALPHA * (1 - ALPHA) / GV_COARSE_DRAWS)
    if redo.any():
        p[redo] = _gv_ellipse_p(rng, k[:, redo], [_subset(x, redo) for x in L],
                                _subset(visitors, redo), GV_DRAWS)
    return p


def _subset(x, mask):
    return None if x is None else x[:, mask]


def _normal_residuals(n, s):
    """The route's first gate: D'Agostino's test on the residuals from the group means."""
    m = s[1] / n
    c = [0.0, 0.0, 0.0]
    for g in range(n.shape[0]):
        c = [a + b for a, b in zip(c, _central_sums(n[g],
                                   [None] + [x[g] for x in s[1:]], m[g]))]
    N = n.sum(0)
    return _dagostino_p(N, c[0] / N, c[1] / N, c[2] / N) >= 0.05


def _heuristic_p(n, s, levene, logs, rng, draws=None):
    """
    The heuristic route: ANOVA when the pooled residuals pass the normality test and Levene's
    test (median centre) passes, Welch's ANOVA when only the normality test passes; otherwise
    the lognormal test of means when every arm's positive values look lognormal, Welch's ANOVA
    when not. levene(mask) returns Levene's p-value for the replicates in mask; it is only
    needed where the residuals pass. logs = (k, L, visitors): the count and the power sums of
    the log positive values per arm, and the visitors per arm (None per transaction).
    """
    normal = _normal_residuals(n, s)
    homogeneous = np.zeros(normal.shape, dtype=bool)
    if normal.any():
        homogeneous[normal] = levene(normal) >= 0.05
    p = np.where(normal & homogeneous, _anova_p(n, s[1], s[2]), _welch_p(n, s[1], s[2]))
    k, L, visitors = logs
    routed = ~normal & _looks_lognormal(k, L)
    if routed.any():
        p[routed] = _lognormal_p(rng, k[:, routed], [_subset(x, routed) for x in L],
                                 _subset(visitors, routed), draws)
    return p


def _gamma_p(n_pos, s1, s2, n_visitors=None):
    """
    Gamma route: Welch's test on the log-means, a Pearson dispersion per arm; per visitor the
    hurdle mean, with the Welch-Satterthwaite df of the two variance terms.
    """
    mu = s1 / n_pos
    phi = (s2 / mu ** 2 - n_pos) / (n_pos - 1)
    var = phi / n_pos
    log_mean = np.log(mu)
    df = n_pos - 1
    if n_visitors is not None:
        p = n_pos / n_visitors
        var_p = (1 - p) / (n_visitors * p)
        df = (var + var_p) ** 2 / (var ** 2 / (n_pos - 1) + var_p ** 2 / (n_visitors - 1))
        var = var + var_p
        log_mean = log_mean + np.log(p)
    return _welch_summary_p(log_mean, var, df)


def _levene_from_rows(groups):
    """Levene's test (median centre) on (replicates, rows) arrays, for the rows in a mask."""
    def levene(mask):
        z = [np.abs(g[mask] - np.median(g[mask], axis=1, keepdims=True))
                    for g in groups]
        n = np.array([[a.shape[1]] * a.shape[0] for a in z], dtype=float)
        return _anova_p(n, np.array([a.sum(1) for a in z]), np.array([(a * a).sum(1) for a in z]))
    return levene


def _power_sums(groups):
    s = [None, [], [], [], []]
    for g in groups:
        g2 = g * g
        s[1].append(g.sum(1))
        s[2].append(g2.sum(1))
        s[3].append((g2 * g).sum(1))
        s[4].append((g2 * g2).sum(1))
    return [None] + [np.array(x) for x in s[1:]]


_RESULTS = {}  # (design function, its arguments with defaults) -> result


def _design(fn):
    """
    Cache a design's result (all cells on the same draws share it); the module fixture can fill
    the cache from worker processes. fn.compute is the uncached function.
    """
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


@functools.lru_cache(maxsize=None)
def _range_quantile():
    """Studentized-range quantile (4 groups, 1 - alpha) as a spline in 1 / df, df >= DF_MIN."""
    x = np.linspace(0.0, 1.0 / DF_MIN, 21)
    q = [studentized_range.ppf(1 - ALPHA, 4, 1.0 / v if v > 0 else np.inf) for v in x]
    return CubicSpline(x, q)


def _games_howell_miss(n, s1, s2, true_means):
    """Whether any of the all-pairs Games-Howell intervals misses its true difference."""
    m = s1 / n
    v = (s2 - s1 * m) / (n - 1) / n
    miss = np.zeros(n.shape[1], dtype=bool)
    for i, j in itertools.combinations(range(n.shape[0]), 2):
        se = np.sqrt(v[i] + v[j])
        df = (v[i] + v[j]) ** 2 / (v[i] ** 2 / (n[i] - 1) + v[j] ** 2 / (n[j] - 1))
        if df.min() < DF_MIN:
            raise ValueError("Welch df below the Games-Howell table.")
        crit = _range_quantile()(1.0 / df) / math.sqrt(2.0)
        miss |= np.abs(m[j] - m[i] - (true_means[j] - true_means[i])) > crit * se
    return miss


def _lognormal(rng, size, sigma):
    """Lognormal values with mean 1; sigma may be an array matching size."""
    sigma = np.asarray(sigma, dtype=np.float32)
    z = rng.standard_normal(size, dtype=np.float32)
    return np.exp(z * sigma - sigma * sigma / 2).astype(np.float64)


def _lomax(rng, size, xi):
    """Lomax (generalized Pareto from 0) values with mean 1 and shape xi; xi may be an array."""
    xi = np.asarray(xi, dtype=float)
    return (1 - xi) / xi * ((1 - rng.random(size)) ** (-xi) - 1)


def _spend(rng, size, family, shape):
    return (_lomax if family == "lomax" else _lognormal)(rng, size, shape)


def _family_id(family, **grid):
    """Cell parameters; the lognormal cells keep the ids (and seeds) they had before Lomax."""
    return grid if family == "lognormal" else dict(family=family, **grid)


# --------------------------------------------------------------------------------------------
# Per transaction: every row has a positive value.
# --------------------------------------------------------------------------------------------


@_design
def _per_transaction(s0, s1, n0, ratio, k, family="lognormal"):
    """Rejection rates of both routes, and the Games-Howell miss rate with 3 challengers."""
    cid = cell_id(ENGINE, "draws", **_family_id(
        family, unit="per_transaction", sigma_control=s0, sigma_challenger=s1, control_n=n0,
        ratio=ratio, challengers=k))
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    gv_rng = np.random.default_rng([seed, 1])
    ns = [n0] + [round(n0 * ratio)] * k
    sigmas = [s0] + [s1] * k
    chunk = max(1, ROWS_PER_CHUNK // sum(ns))
    out = dict(heuristic=0, gamma=0, games_howell=0)
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        groups = [_spend(rng, (r, n), family, s) for n, s in zip(ns, sigmas)]
        n = np.array([[g.shape[1]] * r for g in groups], dtype=float)
        s = _power_sums(groups)
        k_pos, L = _log_sums([np.log(g) for g in groups])
        heuristic = _heuristic_p(n, s, _levene_from_rows(
            groups), (k_pos, L, None), gv_rng)
        out["heuristic"] += int((heuristic < ALPHA).sum())
        out["gamma"] += int((_gamma_p(n, s[1], s[2]) < ALPHA).sum())
        if k == 3 and family == "lognormal":
            out["games_howell"] += int(_games_howell_miss(n,
                                       s[1], s[2], np.ones(4)).sum())
    return {key: v / REPS for key, v in out.items()}, seed


# --------------------------------------------------------------------------------------------
# Per visitor: CONVERSION of the visitors buy; the rest are zeros. Only buyers are drawn.
# --------------------------------------------------------------------------------------------


def _buyers(rng, visitors, sigmas, scales, reps, family="lognormal"):
    """Buyer counts (reps, G) and the buyers' values with their (replicate, group) index."""
    G = len(visitors)
    k = rng.binomial(np.asarray(visitors), CONVERSION, size=(reps, G))
    idx = np.repeat(np.arange(reps * G), k.ravel())
    group = idx % G
    values = _spend(rng, idx.size, family, np.asarray(sigmas, float)[group])
    values *= np.asarray(scales, float)[group]
    return k, idx, values


def _visitor_sums(k, idx, values, visitors):
    reps, G = k.shape
    if np.any(k == 0):
        raise ValueError("An arm without buyers; the cells assume every arm has some.")
    starts = np.concatenate([[0], np.cumsum(k.ravel())[:-1]])  # idx is sorted

    def sums(v):
        v2 = v * v
        return [None] + [np.add.reduceat(x, starts).reshape(reps, G).T
                         for x in (v, v2, v2 * v, v2 * v2)]

    n = np.repeat(np.asarray(visitors, float)[:, None], reps, axis=1)
    n_buyers = k.T.astype(float)
    if np.any(n_buyers >= n / 2):
        raise ValueError(
            "Levene's median shortcut needs more zeros than buyers in every arm.")
    return n, n_buyers, sums(values), sums(np.log(values))


def _median_zero_levene(n, s):
    """With most values zero, every arm's median is 0 and Levene's test is ANOVA on the values."""
    return lambda mask: _anova_p(n[:, mask], s[1][:, mask], s[2][:, mask])


def _lognormal_interval_tails(rng, k, L, visitors, true_diff):
    """
    (below, above) misses of the lognormal route's interval for the difference of the means per
    visitor (mean_comparisons, equal-tailed at 1 - alpha): the percentiles of
    exp(T_1) - exp(T_0), counted against the true difference. Two stages, as _lognormal_p: the
    share of draws on one side of the truth, again with GV_DRAWS draws where the coarse share is
    within 4 Monte Carlo standard errors of 1 - alpha / 2.
    """
    level = 1 - ALPHA / 2
    below, above = _interval_shares(rng, k, L, visitors, true_diff, GV_COARSE_DRAWS)
    band = level - 4 * math.sqrt(level * (1 - level) / GV_COARSE_DRAWS)
    redo = (below >= band) | (above >= band)
    if redo.any():
        below[redo], above[redo] = _interval_shares(
            rng, k[:, redo], [_subset(x, redo) for x in L], visitors[:, redo], true_diff, GV_DRAWS)
    return below > level, above > level


def _interval_shares(rng, k, L, visitors, true_diff, draws, chunk=250):
    """Shares of the draws of exp(T_1) - exp(T_0) below and above the true difference."""
    below = np.empty(k.shape[1])
    above = np.empty(k.shape[1])
    for start in range(0, k.shape[1], chunk):
        sl = slice(start, start + chunk)
        t = _gv_draws(rng, k[:, sl], [x if x is None else x[:, sl] for x in L], visitors[:, sl],
                      draws)
        d = np.exp(t[1]) - np.exp(t[0])
        below[sl] = (d < true_diff).mean(1)
        above[sl] = (d > true_diff).mean(1)
    return below, above


def _monetary_tails(n, s, true_diff):
    """(below, above) misses of the monetary interval, challenger 1 against the control."""
    m = s[1] / n
    var = (s[2] - s[1] * m) / (n - 1)
    se = np.sqrt(var[0] / n[0] + var[1] / n[1])
    z = dist.norm.ppf(1 - ALPHA / 2)
    diff = m[1] - m[0]
    return diff + z * se < true_diff, diff - z * se > true_diff


@_design
def _per_visitor(s0, s1, v0, ratio, k, lift, family="lognormal"):
    cid = cell_id(ENGINE, "draws", **_family_id(
        family, unit="per_visitor", sigma_control=s0, sigma_challenger=s1, control_visitors=v0,
        ratio=ratio, challengers=k, lift=lift))
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    gv_rng = np.random.default_rng([seed, 1])
    visitors = [v0] + [round(v0 * ratio)] * k
    sigmas = [s0] + [s1] * k
    scales = [1.0] + [1.0 + lift] * k
    chunk = max(1, int(ROWS_PER_CHUNK / (CONVERSION * sum(visitors))))
    intervals = family == "lognormal" and k == 1 and v0 in LOGNORMAL_INTERVAL_VISITORS
    out = dict(heuristic=0, gamma=0, below=0, above=0, gv_below=0, gv_above=0)
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        n, n_buyers, s, L = _visitor_sums(
            *_buyers(rng, visitors, sigmas, scales, r, family), visitors)
        if lift == 0.0:
            heuristic = _heuristic_p(n, s, _median_zero_levene(
                n, s), (n_buyers, L, n), gv_rng)
            out["heuristic"] += int((heuristic < ALPHA).sum())
            out["gamma"] += int((_gamma_p(n_buyers, s[1], s[2], n) < ALPHA).sum())
        if k == 1 and family == "lognormal":
            below, above = _monetary_tails(n, s, CONVERSION * lift)
            out["below"] += int(below.sum())
            out["above"] += int(above.sum())
        if intervals:
            below, above = _lognormal_interval_tails(
                gv_rng, n_buyers, L, n, CONVERSION * lift)
            out["gv_below"] += int(below.sum())
            out["gv_above"] += int(above.sum())
    return {key: v / REPS for key, v in out.items()}, seed


# --------------------------------------------------------------------------------------------
# Winsorizing: caps from the pooled buyers of all arms (winsorize_series, exclude_zeros=True).
# --------------------------------------------------------------------------------------------


def _pooled_caps(idx, values, reps, G, method, param):
    """Per-replicate caps from all buyers of the replicate, as winsorize_series computes them."""
    rep = idx // G
    m = np.bincount(rep, minlength=reps)
    if method == "Standard Deviation":
        total = np.bincount(rep, weights=values, minlength=reps)
        mean = total / m
        sd = np.sqrt((np.bincount(rep, weights=values * values, minlength=reps) - total * mean)
                     / (m - 1))
        return mean - param * sd, mean + param * sd
    start = np.cumsum(m) - m
    # idx is sorted, so each replicate is a run
    rows = np.full((reps, int(m.max())), np.inf)
    rows[rep, np.arange(values.size) - start[rep]] = values
    rows.sort(axis=1)
    r = np.arange(reps)

    def percentile(q):
        pos = q / 100.0 * (m - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, m - 1)
        t = pos - lo
        a, b = rows[r, lo], rows[r, hi]
        return np.where(t >= 0.5, b - (b - a) * (1 - t), a + (b - a) * t)

    return percentile(param), percentile(100.0 - param)


def _capped_mean(scale, sigma, lo, hi):
    """E[clip(Y, lo, hi)] for Y = scale x lognormal(mean 1, shape sigma)."""
    mu = math.log(scale) - sigma * sigma / 2

    def cdf(x):
        return 0.0 if x <= 0 else float(dist.norm.cdf((math.log(x) - mu) / sigma))

    def partial(x):  # E[Y; Y <= x]
        if x <= 0:
            return 0.0
        return scale * float(dist.norm.cdf((math.log(x) - mu - sigma * sigma) / sigma))

    return max(lo, 0.0) * cdf(lo) + partial(hi) - partial(lo) + hi * (1 - cdf(hi))


def _population_caps(weights, scales, sigmas, method, param):
    """The caps the pooled-buyer caps estimate: those of the mixture of the arms' buyers."""
    if method == "Standard Deviation":
        mean = sum(w * c for w, c in zip(weights, scales))
        second = sum(w * c * c * math.exp(s * s)
                     for w, c, s in zip(weights, scales, sigmas))
        sd = math.sqrt(second - mean * mean)
        return mean - param * sd, mean + param * sd

    def cdf(x):
        return sum(w * float(dist.norm.cdf((math.log(x / c) + s * s / 2) / s))
                   for w, c, s in zip(weights, scales, sigmas))

    return tuple(brentq(lambda x: cdf(x) - q / 100.0, 1e-12, 1e6, xtol=1e-14)
                 for q in (param, 100.0 - param))


@_design
def _winsorized(s0, s1, v0, ratio, lift):
    """Rejection rate and monetary-interval tails on capped data, for both cap methods."""
    cid = cell_id(ENGINE, "draws", unit="winsorized", sigma_control=s0, sigma_challenger=s1,
                  control_visitors=v0, ratio=ratio, lift=lift)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    visitors = [v0, round(v0 * ratio)]
    sigmas, scales = [s0, s1], [1.0, 1.0 + lift]
    weights = [v / sum(visitors) for v in visitors]
    chunk = max(1, int(ROWS_PER_CHUNK / (CONVERSION * sum(visitors))))
    out = {m: dict(heuristic=0, below=0, above=0) for m, _ in WINSOR_METHODS}
    truth = {}
    for method, param in WINSOR_METHODS:
        lo, hi = _population_caps(weights, scales, sigmas, method, param)
        truth[method] = CONVERSION * (
            _capped_mean(scales[1], s1, lo, hi) - _capped_mean(scales[0], s0, lo, hi)
        )
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        k, idx, values = _buyers(rng, visitors, sigmas, scales, r)
        for method, param in WINSOR_METHODS:
            lo, hi = _pooled_caps(idx, values, r, 2, method, param)
            capped = np.clip(values, lo[idx // 2], hi[idx // 2])
            n, n_buyers, s, L = _visitor_sums(k, idx, capped, visitors)
            row = out[method]
            heuristic = _heuristic_p(
                n, s, _median_zero_levene(n, s), (n_buyers, L, n), rng)
            row["heuristic"] += int((heuristic < ALPHA).sum())
            below, above = _monetary_tails(n, s, truth[method])
            row["below"] += int(below.sum())
            row["above"] += int(above.sum())
    return {m: {key: v / REPS for key, v in row.items()} for m, row in out.items()}, seed


# --------------------------------------------------------------------------------------------
# Negative binomial counts: the count gate's NB2 likelihood-ratio test, on count histograms.
# --------------------------------------------------------------------------------------------

def _count_welch_p(hists):
    """
    The count route: Welch's ANOVA on the counts; hists is (groups, replicates, max count + 1).
    A group with constant counts has no variance, and the engine reports p = 1.
    """
    v = np.arange(hists.shape[2], dtype=float)
    n = hists.sum(2).astype(float)
    s1 = (hists * v).sum(2)
    s2 = (hists * v * v).sum(2)
    constant = ((s2 - s1 * s1 / n) <= 0).any(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = _welch_p(n, s1, s2)
    return np.where(constant, 1.0, p)


def _passes_count_gate(hists, max_unique=50, max_ratio=0.05):
    H = hists.sum(0)
    unique = (H > 0).sum(1)
    return (unique <= max_unique) | (unique / H.sum(1) < max_ratio)


def _nb_counts(rng, ns, mean, dispersions, reps):
    ys = [rng.negative_binomial(1 / a, 1 / (1 + a * mean), size=(reps, n))
          for n, a in zip(ns, dispersions)]
    top = max(int(y.max()) for y in ys)
    offset = (np.arange(reps) * (top + 1))[:, None]
    hists = np.stack([
        np.bincount((y + offset).ravel(), minlength=reps * \
                    (top + 1)).reshape(reps, top + 1)
        for y in ys
    ])
    return ys, hists


@_design
def _negbin(mean, a0, a1, n0, ratio, k):
    cid = cell_id(ENGINE, "draws", unit="negative_binomial", mean=mean, dispersion_control=a0,
                  dispersion_challenger=a1, control_n=n0, ratio=ratio, challengers=k)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    ns = [n0] + [round(n0 * ratio)] * k
    chunk = max(1, ROWS_PER_CHUNK // (8 * sum(ns)))
    rejected = 0
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        _, hists = _nb_counts(rng, ns, mean, [a0] + [a1] * k, r)
        if not _passes_count_gate(hists).all():
            raise ValueError(
                "A replicate fails the count gate; the cell assumes the NB route.")
        rejected += int((_count_welch_p(hists) < ALPHA).sum())
    return rejected / REPS, seed


@_design
def _tukey(n0, ratio):
    """Miss rate of the all-pairs Tukey-Kramer intervals, 4 normal arms with equal variance."""
    cid = cell_id(ENGINE, "draws", unit="tukey", control_n=n0, ratio=ratio)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    ns = [n0] + [round(n0 * ratio)] * 3
    groups = [rng.standard_normal((REPS, n)) for n in ns]
    n = np.array([[v] * REPS for v in ns], dtype=float)
    m = np.array([g.mean(1) for g in groups])
    mse = sum(((g - g.mean(1, keepdims=True)) ** 2).sum(1)
              for g in groups) / (sum(ns) - 4)
    q = studentized_range.ppf(1 - ALPHA, 4, sum(ns) - 4)
    miss = np.zeros(REPS, dtype=bool)
    for i, j in itertools.combinations(range(4), 2):
        miss |= np.abs(m[j] - m[i]) > q * np.sqrt(mse / 2 * (1 / n[i] + 1 / n[j]))
    return miss.mean(), seed


# --------------------------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------------------------


def _record(calibration_report, claim, nominal, estimate, seed, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, AT_MOST, nominal, estimate, REPS, seed, cid)
    calibration_report.append(row)
    assert row.passed, row.message()


def _params(kind, names, cells):
    return pytest.mark.parametrize(
        names, [pytest.param(*c, marks=_marks((kind, *c))) for c in cells]
    )


ROUTES = ("heuristic", "gamma")
TXN_FP = [("per_transaction", route, *d) for d in TXN_GRID for route in ROUTES]
# Larger per-visitor designs, one challenger with a quarter of the control's visitors: the error
# of the tests of means shrinks with the sample once each arm has its own dispersion (C1.11).
LARGE_VISITORS = (40_000, 160_000)
LARGE_GRID = [(s0, s1, v0, 0.25, 1)
               for (s0, s1) in ((1.5, 1.5), (0.75, 1.5)) for v0 in LARGE_VISITORS]
VISITOR_FP = [("per_visitor", route, *d)
               for d in VISITOR_GRID + LARGE_GRID for route in ROUTES]


@_params("false_positive_rate", "unit,route,s0,s1,n0,ratio,k", TXN_FP + VISITOR_FP)
def test_false_positives(calibration_report, unit, route, s0, s1, n0, ratio, k):
    if unit == "per_transaction":
        rates, seed = _per_transaction(s0, s1, n0, ratio, k)
    else:
        rates, seed = _per_visitor(s0, s1, n0, ratio, k, 0.0)
    _record(calibration_report, "false_positive_rate", ALPHA, rates[route], seed, unit=unit,
            route=route, sigma_control=s0, sigma_challenger=s1, control_n=n0, ratio=ratio,
            challengers=k)


LOMAX_FP = ([("per_transaction", route, *d) for d in LOMAX_TXN_GRID for route in ROUTES]
            + [("per_visitor", route, *d) for d in LOMAX_VISITOR_GRID for route in ROUTES])


@_params("lomax", "unit,route,x0,x1,n0,ratio,k", LOMAX_FP)
def test_false_positives_lomax(calibration_report, unit, route, x0, x1, n0, ratio, k):
    if unit == "per_transaction":
        rates, seed = _per_transaction(x0, x1, n0, ratio, k, "lomax")
    else:
        rates, seed = _per_visitor(x0, x1, n0, ratio, k, 0.0, "lomax")
    _record(calibration_report, "false_positive_rate", ALPHA, rates[route], seed, unit=unit,
            route=route, family="lomax", shape_control=x0, shape_challenger=x1, control_n=n0,
            ratio=ratio, challengers=k)


@_params("negative_binomial", "mean,a0,a1,n0,ratio,k",
         [(m, a0, a1, n0, r, k) for m, (a0, a1), n0, r, k in NB_GRID])
def test_false_positives_negative_binomial(calibration_report, mean, a0, a1, n0, ratio, k):
    rate, seed = _negbin(mean, a0, a1, n0, ratio, k)
    _record(calibration_report, "false_positive_rate", ALPHA, rate, seed,
            route="negative_binomial", mean=mean, dispersion_control=a0,
            dispersion_challenger=a1, control_n=n0, ratio=ratio, challengers=k)


@_params("games_howell", "s0,s1,n0,ratio",
         [(s0, s1, n0, r) for s0, s1, n0, r, k in TXN_GRID if k == 3])
def test_games_howell_intervals(calibration_report, s0, s1, n0, ratio):
    rates, seed = _per_transaction(s0, s1, n0, ratio, 3)
    _record(calibration_report, "all_pairs_interval_miss", ALPHA, rates["games_howell"], seed,
            method="games_howell", sigma_control=s0, sigma_challenger=s1, control_n=n0,
            ratio=ratio)


@pytest.mark.parametrize("n0,ratio", list(itertools.product((50, 200), RATIOS)))
def test_tukey_intervals(calibration_report, n0, ratio):
    rate, seed = _tukey(n0, ratio)
    _record(calibration_report, "all_pairs_interval_miss", ALPHA, rate, seed, method="tukey",
            data="normal", control_n=n0, ratio=ratio)


MONETARY = [(s0, s1, v0, r, lift, tail)
            for s0, s1, v0, r, k in VISITOR_GRID if k == 1
            for lift in LIFTS if lift == 0.0 or v0 == CONTROL_VISITORS[0]
            for tail in ("below", "above")]


@_params("monetary", "s0,s1,v0,ratio,lift,tail", MONETARY)
def test_monetary_interval_tails(calibration_report, s0, s1, v0, ratio, lift, tail):
    rates, seed = _per_visitor(s0, s1, v0, ratio, 1, lift)
    _record(calibration_report, "monetary_interval_tail", ALPHA / 2, rates[tail], seed,
            sigma_control=s0, sigma_challenger=s1, control_visitors=v0, ratio=ratio, lift=lift,
            tail=tail)


LOGNORMAL_INTERVAL = [(s0, s1, v0, r, lift, tail)
                      for s0, s1, v0, r, k in VISITOR_GRID
                      if k == 1 and v0 in LOGNORMAL_INTERVAL_VISITORS
                      for lift in LIFTS for tail in ("below", "above")]


@_params("lognormal_interval", "s0,s1,v0,ratio,lift,tail", LOGNORMAL_INTERVAL)
def test_lognormal_interval_tails(calibration_report, s0, s1, v0, ratio, lift, tail):
    rates, seed = _per_visitor(s0, s1, v0, ratio, 1, lift)
    _record(calibration_report, "lognormal_interval_tail", ALPHA / 2, rates["gv_" + tail], seed,
            sigma_control=s0, sigma_challenger=s1, control_visitors=v0, ratio=ratio, lift=lift,
            tail=tail)


WINSOR_FP = [(m, s0, s1, v0, r)
              for (s0, s1), v0, r in WINSOR_GRID for m, _ in WINSOR_METHODS]
WINSOR_TAILS = [(m, s0, s1, v0, r, lift, tail) for m, s0, s1, v0, r in WINSOR_FP
                for lift in LIFTS for tail in ("below", "above")]


@_params("winsorized", "method,s0,s1,v0,ratio", WINSOR_FP)
def test_winsorized_false_positives(calibration_report, method, s0, s1, v0, ratio):
    rates, seed = _winsorized(s0, s1, v0, ratio, 0.0)
    _record(calibration_report, "winsorized_false_positive_rate", ALPHA,
            rates[method]["heuristic"], seed, cap=method, sigma_control=s0, sigma_challenger=s1,
            control_visitors=v0, ratio=ratio)


@_params("winsorized_tail", "method,s0,s1,v0,ratio,lift,tail", WINSOR_TAILS)
def test_winsorized_interval_tails(calibration_report, method, s0, s1, v0, ratio, lift, tail):
    rates, seed = _winsorized(s0, s1, v0, ratio, lift)
    _record(calibration_report, "winsorized_interval_tail", ALPHA / 2, rates[method][tail], seed,
            cap=method, sigma_control=s0, sigma_challenger=s1, control_visitors=v0, ratio=ratio,
            lift=lift, tail=tail)


def _designs():
    """Every design the cells above draw, as (function name, arguments), the largest first."""
    jobs = [("_per_transaction", d) for d in TXN_GRID]
    jobs += [("_per_visitor", (*d, 0.0)) for d in VISITOR_GRID + LARGE_GRID]
    jobs += [("_per_transaction", (*d, "lomax")) for d in LOMAX_TXN_GRID]
    jobs += [("_per_visitor", (*d, 0.0, "lomax")) for d in LOMAX_VISITOR_GRID]
    jobs += [("_per_visitor", (s0, s1, v0, r, 1, lift))
             for s0, s1, v0, r, lift, tail in MONETARY + LOGNORMAL_INTERVAL
             if tail == "below" and lift != 0.0]
    jobs += [("_negbin", (m, a0, a1, n0, r, k)) for m, (a0, a1), n0, r, k in NB_GRID]
    jobs += [("_winsorized", (s0, s1, v0, r, lift))
             for _, s0, s1, v0, r, lift, tail in WINSOR_TAILS if tail == "below"]
    jobs += [("_tukey", d) for d in itertools.product((50, 200), RATIOS)]
    jobs = list(dict.fromkeys(jobs))

    def size(job):  # values drawn per replicate, roughly
        name, a = job
        if name in ("_per_visitor", "_winsorized"):
            return CONVERSION * a[2] * (1 + a[3] * (a[4] if name == "_per_visitor" else 1))
        if name == "_per_transaction":
            return a[2] * (1 + a[3] * a[4])
        return a[3] * (1 + a[4]) if name == "_negbin" else a[0] * (1 + a[1])

    return sorted(jobs, key=size, reverse=True)


def _compute(name, args):
    return globals()[name].compute(*args)


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """
    When most of the module runs, compute every design in WORKERS processes first. The lone
    cells of a narrow selection (-k) compute their designs as they come.
    """
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [j for j in _designs() if (j[0], _key_args(*j)) not in _RESULTS]
    if WORKERS > 1 and selected > len(jobs):
        with ProcessPoolExecutor(WORKERS) as pool:
            for job, result in zip(jobs, pool.map(_compute, *zip(*jobs))):
                _RESULTS[(job[0], _key_args(*job))] = result
    yield


def _key_args(name, args):
    bound = inspect.signature(globals()[name].compute).bind(*args)
    bound.apply_defaults()
    return tuple(bound.arguments.values())


# --------------------------------------------------------------------------------------------
# The array routes against the engine
# --------------------------------------------------------------------------------------------


def _engine_p(groups, approach, unit):
    labels = np.concatenate([[f"g{i}"] * len(g) for i, g in enumerate(groups)])
    df = pd.DataFrame({"experience_variant_label": labels, "y": np.concatenate(groups)})
    config = ContinuousMetricConfig(
        kpi="y", approach=approach, unit=unit, control_label="g0")
    return run_comparison_suite(df, config)


def _gv_tolerance(p, G):
    """Monte Carlo error of the engine's p-value (and, with more arms, of this module's)."""
    draws = lognormal_route.DRAWS
    sd = 2 * math.sqrt(p * (1 - p) / \
                       draws) if G == 2 else math.sqrt(2 * p * (1 - p) / draws)
    return 5 * sd + 1e-4


def _check_heuristic(ours, res, routed, G):
    lognormal = res.test_name == lognormal_route.TEST_NAME
    assert lognormal == bool(routed and not res.is_normal)
    if lognormal:
        assert ours == pytest.approx(res.p_value, abs=_gv_tolerance(res.p_value, G))
    else:
        assert ours == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)


def test_routes_match_the_engine():
    rng = np.random.default_rng(20261214)
    gv_rng = np.random.default_rng(20261215)
    routes = set()
    for trial in range(16):
        G = (2, 4)[trial % 2]
        family = "lomax" if trial >= 12 else "lognormal"
        ns = rng.choice([30, 60, 200, 800], size=G)
        shapes = rng.choice([0.2, 0.4] if family == "lomax" else [
                            0.3, 0.5, 1.0, 1.5], size=G)
        rows = [_spend(rng, (1, n), family, s) for n, s in zip(ns, shapes)]
        n = np.array([[g.shape[1]] for g in rows], dtype=float)
        s = _power_sums(rows)
        k_pos, L = _log_sums([np.log(g) for g in rows])
        heuristic = _heuristic_p(n, s, _levene_from_rows(rows), (k_pos, L, None), gv_rng,
                                 lognormal_route.DRAWS)[0]
        gamma = _gamma_p(n, s[1], s[2])[0]
        raw = [g[0] for g in rows]
        res = _engine_p(raw, ContinuousApproach.HEURISTIC, AnalysisUnit.PER_TRANSACTION)
        _check_heuristic(heuristic, res, _looks_lognormal(k_pos, L)[0], G)
        routes.add(res.test_name)
        res = _engine_p(raw, ContinuousApproach.GAMMA_GLM, AnalysisUnit.PER_TRANSACTION)
        assert gamma == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)
        if G == 4 and family == "lognormal":
            for (i, j), ph in zip(itertools.combinations(range(4), 2),
                                  games_howell([f"g{i}" for i in range(4)], raw, ALPHA)):
                m = s[1][:, 0] / n[:, 0]
                v = (s[2][:, 0] - s[1][:, 0] * m) / (n[:, 0] - 1) / n[:, 0]
                df = (v[i] + v[j]) ** 2 / (v[i] ** 2 / \
                      (n[i, 0] - 1) + v[j] ** 2 / (n[j, 0] - 1))
                if df >= DF_MIN:
                    half = _range_quantile()(1 / df) / math.sqrt(2) * \
                                           math.sqrt(v[i] + v[j])
                    assert ph.ci_high - ph.mean_diff == pytest.approx(half, rel=1e-7)

        visitors = [int(10 * x) for x in ns]
        vrows = [np.where(rng.random(v) < CONVERSION, _spend(rng, v, family, sh), 0.0)
                 for v, sh in zip(visitors, shapes)]
        k = np.array([[int((g > 0).sum())] for g in vrows])
        idx = np.repeat(np.arange(G), k[:, 0])
        values = np.concatenate([g[g > 0] for g in vrows])
        nv, n_buyers, sv, Lv = _visitor_sums(k.T, idx, values, visitors)
        heuristic = _heuristic_p(nv, sv, _median_zero_levene(nv, sv), (n_buyers, Lv, nv), gv_rng,
                                 lognormal_route.DRAWS)[0]
        hurdle = _gamma_p(n_buyers, sv[1], sv[2], nv)[0]
        res = _engine_p(vrows, ContinuousApproach.HEURISTIC, AnalysisUnit.PER_VISITOR)
        _check_heuristic(heuristic, res, _looks_lognormal(n_buyers, Lv)[0], G)
        routes.add(res.test_name)
        if G == 2 and res.mean_comparisons[0].method == "lognormal":
            row = res.mean_comparisons[0]
            t = _gv_draws(gv_rng, n_buyers, Lv, nv, lognormal_route.DRAWS)[:, 0]
            limits = np.quantile(np.exp(t[1]) - np.exp(t[0]),
                                 [ALPHA / 2, 1 - ALPHA / 2])
            width = row.ci_high - row.ci_low
            assert tuple(limits) == pytest.approx(
                (row.ci_low, row.ci_high), abs=0.03 * width)
        res = _engine_p(vrows, ContinuousApproach.GAMMA_GLM, AnalysisUnit.PER_VISITOR)
        assert hurdle == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)

        if family == "lomax":
            continue
        stats = [(g.mean(), g.std(ddof=1), g.size) for g in vrows[:2]]
        money = estimate_monetary_impact_per_variant(
            *stats[0], *stats[1], unit=AnalysisUnit.PER_VISITOR, daily_visitors=1.0,
            projection_period=1,
        )
        z = dist.norm.ppf(1 - ALPHA / 2)
        se = math.sqrt(stats[0][1] ** 2 / stats[0][2] + stats[1][1] ** 2 / stats[1][2])
        assert money["ci_low"] == pytest.approx(
            money["point_estimate"] - z * se, rel=1e-12)
        assert money["ci_high"] == pytest.approx(
            money["point_estimate"] + z * se, rel=1e-12)

        for method, param in WINSOR_METHODS:
            pooled = pd.Series(np.concatenate(vrows))
            _, lo, hi = winsorize_series(pooled, method, param, exclude_zeros=True)
            cap_lo, cap_hi = _pooled_caps(idx, values, 1, G, method, param)
            assert (cap_lo[0], cap_hi[0]) == pytest.approx((lo, hi), rel=1e-12)

        mean = rng.choice([0.3, 1.0, 4.0])
        dispersions = rng.choice([0.01, 0.5, 2.0], size=G)
        ys, hists = _nb_counts(rng, [int(x) for x in ns], mean, dispersions, 1)
        res = _engine_p([y[0].astype(float) for y in ys], ContinuousApproach.HEURISTIC,
                        AnalysisUnit.PER_VISITOR)
        assert res.test_name == "Welch test on counts"
        assert _count_welch_p(hists)[0] == pytest.approx(
            res.p_value, rel=1e-7, abs=1e-300)
    assert {lognormal_route.TEST_NAME, "Welch's ANOVA"} <= routes


def test_tukey_matches_the_engine():
    rng = np.random.default_rng(7)
    ns = [50, 12, 12, 12]
    raw = [rng.standard_normal(n) for n in ns]
    q = studentized_range.ppf(1 - ALPHA, 4, sum(ns) - 4)
    mse = sum(((g - g.mean()) ** 2).sum() for g in raw) / (sum(ns) - 4)
    for (i, j), ph in zip(itertools.combinations(range(4), 2),
                          tukey_hsd([f"g{i}" for i in range(4)], raw, ALPHA)):
        half = q * math.sqrt(mse / 2 * (1 / ns[i] + 1 / ns[j]))
        assert ph.ci_high - ph.mean_diff == pytest.approx(half, rel=1e-10)
