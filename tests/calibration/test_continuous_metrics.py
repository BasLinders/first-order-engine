"""
Calibration cells of the continuous-metric engine (`run_comparison_suite`), roadmap C1.3.

Monte Carlo, 20,000 replicates a cell, alpha = 0.05. The data are lognormal with mean 1 (a
challenger's values scaled by 1 + lift), with tail heaviness (the lognormal shape sigma) as a
grid dimension, or negative binomial (NB2) counts. Each route of the engine is reproduced on
arrays from per-arm power sums, medians and count histograms; `test_routes_match_the_engine`
checks every route against `run_comparison_suite` and the helpers on simulated data sets.

Claims (docs/dev/design/calibration-gate.md, section 8):

- false positives, at most alpha: the global test of equal means, under equal means, on the
  heuristic route (normality and Levene's test choose ANOVA or Welch's ANOVA) and the Gamma
  route (Wald test of means; per visitor the two-part hurdle mean), per transaction and per
  visitor (5% of visitors buy), with 1 and 3 challengers; on negative binomial counts, the count
  gate's likelihood-ratio test;
- all-pairs intervals, at most alpha missed: Games-Howell on the lognormal designs, Tukey-Kramer
  on normal data with equal variances (its own assumptions);
- the monetary projection's interval (`estimate_monetary_impact_per_variant`, per visitor): each
  tail misses at most alpha / 2, at a true lift of 0% and 30%;
- winsorized data (`winsorize_series`, caps from the pooled buyers of both arms): the
  false-positive rate under identical arms, and the monetary interval's tails around the
  difference of the capped means (the estimand once values are capped), at lifts 0% and 30%.

Cells listed in C1_11 fail: a dispersion shared by all arms (Gamma route, hurdle, negative
binomial) misstates the variance of an arm whose spread differs, and a test of means on
heavy-tailed data stays skewed at these sample sizes when arm sizes or shapes differ (roadmap
C1.11). Cells in NEAR_TOLERANCE sit within 5 MC standard errors of the tolerance and are not
strict expected failures.

Design: docs/dev/design/calibration-gate.md.
"""

import functools
import itertools
import math
import os

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import betainc, gammaincc
from scipy.stats import studentized_range

from _cells import AT_MOST, cell_id, evaluate, seed_for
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
NB_DISPERSIONS = ((0.5, 0.5), (2.0, 2.0), (2.0, 0.5), (0.5, 2.0))  # control, challengers
NB_CONTROL_N = (200,)
NB_CHALLENGERS = (1,)
WINSOR_VISITORS = (2_000,)

DF_MIN = 10.0  # smallest Welch df the Games-Howell table covers


def _f_sf(x, d1, d2):
    """Upper tail of F(d1, d2), in closed form (the engine integrates it numerically)."""
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * x))


def _chi2_sf(x, df):
    return gammaincc(df / 2.0, x / 2.0)


def _with_three(control_sizes, largest_with_three):
    return [
        (s0, s1, n0, ratio, k)
        for (s0, s1), n0, ratio, k in itertools.product(SHAPES, control_sizes, RATIOS, CHALLENGERS)
        if k == 1 or n0 <= largest_with_three
    ]


TXN_GRID = _with_three(CONTROL_N, 200)  # three challengers everywhere
VISITOR_GRID = _with_three(CONTROL_VISITORS, 2_000)
NB_GRID = list(itertools.product(NB_MEANS, NB_DISPERSIONS, NB_CONTROL_N, RATIOS, NB_CHALLENGERS))
WINSOR_GRID = list(itertools.product(WINSOR_SHAPES, WINSOR_VISITORS, RATIOS))

# Expected failures, keyed by the kind of cell and its parameters. C1_11: more than 5 MC standard
# errors over the tolerance (roadmap C1.11: a dispersion shared by all arms, or a test of means on
# heavy tails). NEAR_TOLERANCE: cells clearly above nominal (more than 1 MC SE) and within 5 MC
# standard errors of the tolerance, which can land on either side with other draws (section 3.2).
C1_11 = {
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.75, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 0.75, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 50, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.75, 1.5, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 0.75, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.5, 0.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 2000, 0.25, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 2000, 4.0, 3),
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
    ('negative_binomial', 0.5, 2.0, 0.5, 200, 4.0, 1),
    ('negative_binomial', 3.0, 0.5, 2.0, 200, 0.25, 1),
    ('negative_binomial', 3.0, 2.0, 0.5, 200, 1.0, 1),
    ('negative_binomial', 3.0, 2.0, 0.5, 200, 4.0, 1),
    ('winsorized', 'Percentile', 1.0, 1.0, 2000, 0.25),
    ('winsorized', 'Percentile', 1.5, 1.5, 2000, 0.25),
    ('winsorized', 'Percentile', 1.5, 1.5, 2000, 4.0),
    ('winsorized', 'Standard Deviation', 1.0, 1.0, 2000, 0.25),
    ('winsorized', 'Standard Deviation', 1.5, 1.5, 2000, 0.25),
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
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 0.5, 0.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 1.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.0, 1.0, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'gamma', 1.5, 1.5, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 200, 0.25, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 50, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.5, 0.5, 50, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 0.75, 1.5, 50, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 200, 4.0, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 200, 4.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.0, 1.0, 50, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 0.75, 200, 0.25, 1),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 200, 1.0, 3),
    ('false_positive_rate', 'per_transaction', 'heuristic', 1.5, 1.5, 50, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 0.5, 0.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.0, 1.0, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 10000, 1.0, 1),
    ('false_positive_rate', 'per_visitor', 'gamma', 1.5, 1.5, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.5, 0.5, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.5, 0.5, 2000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.5, 0.5, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.5, 0.5, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 0.75, 1.5, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 10000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 2000, 1.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 2000, 4.0, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.0, 1.0, 2000, 4.0, 3),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 0.75, 10000, 0.25, 1),
    ('false_positive_rate', 'per_visitor', 'heuristic', 1.5, 1.5, 2000, 1.0, 3),
    ('games_howell', 0.5, 0.5, 200, 0.25),
    ('games_howell', 0.75, 1.5, 200, 4.0),
    ('games_howell', 1.0, 1.0, 200, 4.0),
    ('games_howell', 1.0, 1.0, 50, 4.0),
    ('games_howell', 1.5, 0.75, 200, 0.25),
    ('games_howell', 1.5, 1.5, 200, 4.0),
    ('games_howell', 1.5, 1.5, 50, 4.0),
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
    ('negative_binomial', 0.5, 0.5, 2.0, 200, 1.0, 1),
    ('negative_binomial', 0.5, 2.0, 0.5, 200, 1.0, 1),
    ('negative_binomial', 3.0, 0.5, 2.0, 200, 1.0, 1),
    ('negative_binomial', 3.0, 2.0, 2.0, 200, 0.25, 1),
    ('winsorized', 'Percentile', 1.0, 1.0, 2000, 4.0),
    ('winsorized', 'Standard Deviation', 1.0, 1.0, 2000, 4.0),
    ('winsorized', 'Standard Deviation', 1.5, 1.5, 2000, 4.0),
    ('winsorized_tail', 'Percentile', 1.0, 1.0, 2000, 1.0, 0.3, 'below'),
    ('winsorized_tail', 'Percentile', 1.5, 1.5, 2000, 1.0, 0.3, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.0, 1.0, 2000, 1.0, 0.3, 'below'),
    ('winsorized_tail', 'Standard Deviation', 1.5, 1.5, 2000, 1.0, 0.3, 'below'),
}


def _marks(key):
    if key in C1_11:
        return pytest.mark.xfail(
            reason="shared dispersion or heavy tails (roadmap C1.11)", strict=STRICT
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (roadmap C1.11)", strict=False)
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


def _welch_p(n, s1, s2):
    G = n.shape[0]
    m = s1 / n
    w = n / ((s2 - s1 * m) / (n - 1))
    w_sum = w.sum(0)
    lam = (((1 - w / w_sum) ** 2) / (n - 1)).sum(0)
    num = (w * (m - (w * m).sum(0) / w_sum) ** 2).sum(0) / (G - 1)
    F = num / (1 + 2.0 * (G - 2) / (G * G - 1) * lam)
    return _f_sf(F, G - 1, (G * G - 1) / (3 * lam))


def _heuristic_p(n, s, levene):
    """
    The heuristic route: ANOVA when the pooled residuals pass the normality test and Levene's
    test (median centre) passes, Welch's ANOVA otherwise. levene(mask) returns Levene's p-value
    for the replicates in mask; it is only needed where the residuals pass.
    """
    m = s[1] / n
    c = [0.0, 0.0, 0.0]
    for g in range(n.shape[0]):
        c = [a + b for a, b in zip(c, _central_sums(n[g], [None] + [x[g] for x in s[1:]], m[g]))]
    N = n.sum(0)
    normal = _dagostino_p(N, c[0] / N, c[1] / N, c[2] / N) >= 0.05
    homogeneous = np.zeros(normal.shape, dtype=bool)
    if normal.any():
        homogeneous[normal] = levene(normal) >= 0.05
    return np.where(normal & homogeneous, _anova_p(n, s[1], s[2]), _welch_p(n, s[1], s[2]))


def _gamma_p(n_pos, s1, s2, n_visitors=None):
    """Gamma route: Wald test of equal means, one Pearson dispersion; per visitor the hurdle."""
    G = n_pos.shape[0]
    mu = s1 / n_pos
    phi = (s2 / mu ** 2 - n_pos).sum(0) / (n_pos.sum(0) - G)
    var = phi / n_pos
    log_mean = np.log(mu)
    if n_visitors is not None:
        p = n_pos / n_visitors
        var = var + (1 - p) / (n_visitors * p)
        log_mean = log_mean + np.log(p)
    w = 1 / var
    centre = (w * log_mean).sum(0) / w.sum(0)
    return _chi2_sf((w * (log_mean - centre) ** 2).sum(0), G - 1)


def _levene_from_rows(groups):
    """Levene's test (median centre) on (replicates, rows) arrays, for the rows in a mask."""
    def levene(mask):
        z = [np.abs(g[mask] - np.median(g[mask], axis=1, keepdims=True)) for g in groups]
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


# --------------------------------------------------------------------------------------------
# Per transaction: every row has a positive value.
# --------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _per_transaction(s0, s1, n0, ratio, k):
    """Rejection rates of both routes, and the Games-Howell miss rate with 3 challengers."""
    cid = cell_id(ENGINE, "draws", unit="per_transaction", sigma_control=s0,
                  sigma_challenger=s1, control_n=n0, ratio=ratio, challengers=k)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    ns = [n0] + [round(n0 * ratio)] * k
    sigmas = [s0] + [s1] * k
    chunk = max(1, ROWS_PER_CHUNK // sum(ns))
    out = dict(heuristic=0, gamma=0, games_howell=0)
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        groups = [_lognormal(rng, (r, n), s) for n, s in zip(ns, sigmas)]
        n = np.array([[g.shape[1]] * r for g in groups], dtype=float)
        s = _power_sums(groups)
        out["heuristic"] += int((_heuristic_p(n, s, _levene_from_rows(groups)) < ALPHA).sum())
        out["gamma"] += int((_gamma_p(n, s[1], s[2]) < ALPHA).sum())
        if k == 3:
            out["games_howell"] += int(_games_howell_miss(n, s[1], s[2], np.ones(4)).sum())
    return {key: v / REPS for key, v in out.items()}, seed


# --------------------------------------------------------------------------------------------
# Per visitor: CONVERSION of the visitors buy; the rest are zeros. Only buyers are drawn.
# --------------------------------------------------------------------------------------------


def _buyers(rng, visitors, sigmas, scales, reps):
    """Buyer counts (reps, G) and the buyers' values with their (replicate, group) index."""
    G = len(visitors)
    k = rng.binomial(np.asarray(visitors), CONVERSION, size=(reps, G))
    idx = np.repeat(np.arange(reps * G), k.ravel())
    group = idx % G
    values = _lognormal(rng, idx.size, np.asarray(sigmas, float)[group])
    values *= np.asarray(scales, float)[group]
    return k, idx, values


def _visitor_sums(k, idx, values, visitors):
    reps, G = k.shape
    if np.any(k == 0):
        raise ValueError("An arm without buyers; the cells assume every arm has some.")
    starts = np.concatenate([[0], np.cumsum(k.ravel())[:-1]])  # idx is sorted
    v2 = values * values
    s = [None] + [np.add.reduceat(x, starts).reshape(reps, G).T
                  for x in (values, v2, v2 * values, v2 * v2)]
    n = np.repeat(np.asarray(visitors, float)[:, None], reps, axis=1)
    n_buyers = k.T.astype(float)
    if np.any(n_buyers >= n / 2):
        raise ValueError("Levene's median shortcut needs more zeros than buyers in every arm.")
    return n, n_buyers, s


def _median_zero_levene(n, s):
    """With most values zero, every arm's median is 0 and Levene's test is ANOVA on the values."""
    return lambda mask: _anova_p(n[:, mask], s[1][:, mask], s[2][:, mask])


def _monetary_tails(n, s, true_diff):
    """(below, above) misses of the monetary interval, challenger 1 against the control."""
    m = s[1] / n
    var = (s[2] - s[1] * m) / (n - 1)
    se = np.sqrt(var[0] / n[0] + var[1] / n[1])
    z = dist.norm.ppf(1 - ALPHA / 2)
    diff = m[1] - m[0]
    return diff + z * se < true_diff, diff - z * se > true_diff


@functools.lru_cache(maxsize=None)
def _per_visitor(s0, s1, v0, ratio, k, lift):
    cid = cell_id(ENGINE, "draws", unit="per_visitor", sigma_control=s0, sigma_challenger=s1,
                  control_visitors=v0, ratio=ratio, challengers=k, lift=lift)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    visitors = [v0] + [round(v0 * ratio)] * k
    sigmas = [s0] + [s1] * k
    scales = [1.0] + [1.0 + lift] * k
    chunk = max(1, int(ROWS_PER_CHUNK / (CONVERSION * sum(visitors))))
    out = dict(heuristic=0, gamma=0, below=0, above=0)
    for start in range(0, REPS, chunk):
        r = min(chunk, REPS - start)
        n, n_buyers, s = _visitor_sums(*_buyers(rng, visitors, sigmas, scales, r), visitors)
        if lift == 0.0:
            out["heuristic"] += int((_heuristic_p(n, s, _median_zero_levene(n, s)) < ALPHA).sum())
            out["gamma"] += int((_gamma_p(n_buyers, s[1], s[2], n) < ALPHA).sum())
        if k == 1:
            below, above = _monetary_tails(n, s, CONVERSION * lift)
            out["below"] += int(below.sum())
            out["above"] += int(above.sum())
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
    rows = np.full((reps, int(m.max())), np.inf)  # idx is sorted, so each replicate is a run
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
        second = sum(w * c * c * math.exp(s * s) for w, c, s in zip(weights, scales, sigmas))
        sd = math.sqrt(second - mean * mean)
        return mean - param * sd, mean + param * sd

    def cdf(x):
        return sum(w * float(dist.norm.cdf((math.log(x / c) + s * s / 2) / s))
                   for w, c, s in zip(weights, scales, sigmas))

    return tuple(brentq(lambda x: cdf(x) - q / 100.0, 1e-12, 1e6, xtol=1e-14)
                 for q in (param, 100.0 - param))


@functools.lru_cache(maxsize=None)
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
            n, _, s = _visitor_sums(k, idx, capped, visitors)
            row = out[method]
            row["heuristic"] += int((_heuristic_p(n, s, _median_zero_levene(n, s)) < ALPHA).sum())
            below, above = _monetary_tails(n, s, truth[method])
            row["below"] += int(below.sum())
            row["above"] += int(above.sum())
    return {m: {key: v / REPS for key, v in row.items()} for m, row in out.items()}, seed


# --------------------------------------------------------------------------------------------
# Negative binomial counts: the count gate's NB2 likelihood-ratio test, on count histograms.
# --------------------------------------------------------------------------------------------

NB_GRID_ALPHA = np.concatenate([[0.0], np.logspace(-8, 4, 25)])
GOLDEN = (math.sqrt(5) - 1) / 2


def _nb_profile(tail, n, T, a):
    """
    NB2 log-likelihood at dispersion a (one value per replicate) with each group's mean at its
    sample mean, without the dispersion-free sum of log y!. tail[:, j] counts values above j.
    """
    m = T / n
    j = np.arange(tail.shape[1], dtype=float)
    ll = (np.log1p(a[:, None] * j[None, :]) * tail).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll += (T * np.where(m > 0, np.log(m), 0.0)).sum(0)
        positive = a > 0
        a_safe = np.where(positive, a, 1.0)
        nb = -((T + n / a_safe) * np.log1p(a_safe * m)).sum(0)
    return ll + np.where(positive, nb, -(n * m).sum(0))


def _nb_maximum(tail, n, T, iterations=30):
    """Largest profile log-likelihood over a >= 0: a log grid, then golden section."""
    R = tail.shape[0]
    values = np.stack([_nb_profile(tail, n, T, np.full(R, g)) for g in NB_GRID_ALPHA], axis=1)
    i = values.argmax(1)
    best = values[np.arange(R), i]
    lo = NB_GRID_ALPHA[np.maximum(i - 1, 0)]
    hi = NB_GRID_ALPHA[np.minimum(i + 1, NB_GRID_ALPHA.size - 1)]
    log_scale = lo > 0
    a = np.where(log_scale, np.log(np.where(log_scale, lo, 1.0)), lo)
    b = np.where(log_scale, np.log(hi), hi)

    def at(x):
        return np.where(log_scale, np.exp(x), x)

    c, d = b - GOLDEN * (b - a), a + GOLDEN * (b - a)
    fc, fd = _nb_profile(tail, n, T, at(c)), _nb_profile(tail, n, T, at(d))
    for _ in range(iterations):
        left = fc > fd
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        c, d = b - GOLDEN * (b - a), a + GOLDEN * (b - a)
        fc, fd = _nb_profile(tail, n, T, at(c)), _nb_profile(tail, n, T, at(d))
    return np.maximum(best, np.maximum(fc, fd))


def _negbin_p(hists):
    """LRT p-value per replicate; hists is (groups, replicates, max count + 1)."""
    v = np.arange(hists.shape[2], dtype=float)
    n = hists.sum(2).astype(float)
    T = (hists * v).sum(2)
    H = hists.sum(0).astype(float)
    tail = H[:, ::-1].cumsum(1)[:, ::-1][:, 1:]
    ll_alt = _nb_maximum(tail, n, T)
    ll_null = _nb_maximum(tail, n.sum(0, keepdims=True), T.sum(0, keepdims=True))
    p = _chi2_sf(np.maximum(2 * (ll_alt - ll_null), 0.0), hists.shape[0] - 1)
    return np.where(T.sum(0) > 0, p, 1.0)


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
        np.bincount((y + offset).ravel(), minlength=reps * (top + 1)).reshape(reps, top + 1)
        for y in ys
    ])
    return ys, hists


@functools.lru_cache(maxsize=None)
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
            raise ValueError("A replicate fails the count gate; the cell assumes the NB route.")
        rejected += int((_negbin_p(hists) < ALPHA).sum())
    return rejected / REPS, seed


@functools.lru_cache(maxsize=None)
def _tukey(n0, ratio):
    """Miss rate of the all-pairs Tukey-Kramer intervals, 4 normal arms with equal variance."""
    cid = cell_id(ENGINE, "draws", unit="tukey", control_n=n0, ratio=ratio)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    ns = [n0] + [round(n0 * ratio)] * 3
    groups = [rng.standard_normal((REPS, n)) for n in ns]
    n = np.array([[v] * REPS for v in ns], dtype=float)
    m = np.array([g.mean(1) for g in groups])
    mse = sum(((g - g.mean(1, keepdims=True)) ** 2).sum(1) for g in groups) / (sum(ns) - 4)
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


TXN_FP = [("per_transaction", route, *d) for d in TXN_GRID for route in ("heuristic", "gamma")]
VISITOR_FP = [("per_visitor", route, *d) for d in VISITOR_GRID for route in ("heuristic", "gamma")]


@_params("false_positive_rate", "unit,route,s0,s1,n0,ratio,k", TXN_FP + VISITOR_FP)
def test_false_positives(calibration_report, unit, route, s0, s1, n0, ratio, k):
    if unit == "per_transaction":
        rates, seed = _per_transaction(s0, s1, n0, ratio, k)
    else:
        rates, seed = _per_visitor(s0, s1, n0, ratio, k, 0.0)
    _record(calibration_report, "false_positive_rate", ALPHA, rates[route], seed, unit=unit,
            route=route, sigma_control=s0, sigma_challenger=s1, control_n=n0, ratio=ratio,
            challengers=k)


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


WINSOR_FP = [(m, s0, s1, v0, r) for (s0, s1), v0, r in WINSOR_GRID for m, _ in WINSOR_METHODS]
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


# --------------------------------------------------------------------------------------------
# The array routes against the engine
# --------------------------------------------------------------------------------------------


def _engine_p(groups, approach, unit):
    labels = np.concatenate([[f"g{i}"] * len(g) for i, g in enumerate(groups)])
    df = pd.DataFrame({"experience_variant_label": labels, "y": np.concatenate(groups)})
    config = ContinuousMetricConfig(kpi="y", approach=approach, unit=unit, control_label="g0")
    return run_comparison_suite(df, config)


def _visitor_rows(rng, visitors, sigmas, scales):
    return [np.where(rng.random(v) < CONVERSION, c * _lognormal(rng, v, s), 0.0)
            for v, s, c in zip(visitors, sigmas, scales)]


def test_routes_match_the_engine():
    rng = np.random.default_rng(20261214)
    for trial in range(12):
        G = (2, 4)[trial % 2]
        ns = rng.choice([30, 60, 200, 800], size=G)
        sigmas = rng.choice([0.3, 0.5, 1.0, 1.5], size=G)
        rows = [_lognormal(rng, (1, n), s) for n, s in zip(ns, sigmas)]
        n = np.array([[g.shape[1]] for g in rows], dtype=float)
        s = _power_sums(rows)
        heuristic = _heuristic_p(n, s, _levene_from_rows(rows))[0]
        gamma = _gamma_p(n, s[1], s[2])[0]
        raw = [g[0] for g in rows]
        res = _engine_p(raw, ContinuousApproach.HEURISTIC, AnalysisUnit.PER_TRANSACTION)
        assert heuristic == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)
        res = _engine_p(raw, ContinuousApproach.GAMMA_GLM, AnalysisUnit.PER_TRANSACTION)
        assert gamma == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)
        if G == 4:
            for (i, j), ph in zip(itertools.combinations(range(4), 2),
                                  games_howell([f"g{i}" for i in range(4)], raw, ALPHA)):
                m = s[1][:, 0] / n[:, 0]
                v = (s[2][:, 0] - s[1][:, 0] * m) / (n[:, 0] - 1) / n[:, 0]
                df = (v[i] + v[j]) ** 2 / (v[i] ** 2 / (n[i, 0] - 1) + v[j] ** 2 / (n[j, 0] - 1))
                if df >= DF_MIN:
                    half = _range_quantile()(1 / df) / math.sqrt(2) * math.sqrt(v[i] + v[j])
                    assert ph.ci_high - ph.mean_diff == pytest.approx(half, rel=1e-7)

        visitors = [int(10 * x) for x in ns]
        vrows = _visitor_rows(rng, visitors, sigmas, [1.0] * G)
        k = np.array([[int((g > 0).sum())] for g in vrows])
        idx = np.repeat(np.arange(G), k[:, 0])
        values = np.concatenate([g[g > 0] for g in vrows])
        nv, n_buyers, sv = _visitor_sums(k.T, idx, values, visitors)
        heuristic = _heuristic_p(nv, sv, _median_zero_levene(nv, sv))[0]
        hurdle = _gamma_p(n_buyers, sv[1], sv[2], nv)[0]
        res = _engine_p(vrows, ContinuousApproach.HEURISTIC, AnalysisUnit.PER_VISITOR)
        assert heuristic == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)
        res = _engine_p(vrows, ContinuousApproach.GAMMA_GLM, AnalysisUnit.PER_VISITOR)
        assert hurdle == pytest.approx(res.p_value, rel=1e-9, abs=1e-300)

        stats = [(g.mean(), g.std(ddof=1), g.size) for g in vrows[:2]]
        money = estimate_monetary_impact_per_variant(
            *stats[0], *stats[1], unit=AnalysisUnit.PER_VISITOR, daily_visitors=1.0,
            projection_period=1,
        )
        z = dist.norm.ppf(1 - ALPHA / 2)
        se = math.sqrt(stats[0][1] ** 2 / stats[0][2] + stats[1][1] ** 2 / stats[1][2])
        assert money["ci_low"] == pytest.approx(money["point_estimate"] - z * se, rel=1e-12)
        assert money["ci_high"] == pytest.approx(money["point_estimate"] + z * se, rel=1e-12)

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
        assert res.test_name == "Negative Binomial Regression (LRT)"
        assert _negbin_p(hists)[0] == pytest.approx(res.p_value, rel=1e-7, abs=1e-300)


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
