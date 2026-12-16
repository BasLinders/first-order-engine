"""
Relative-lift intervals (roadmap C1.5): Fieller and MOVER with Wilson limits.

Derivation: docs/dev/derivations/relative-lift-intervals.md.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from foe.core.models import (
    AlternativeHypothesis,
    BoschlooResult,
    ExperimentInput,
    FrequentistResult,
)
from foe.frequentist import (
    BoschlooEngine,
    compute_mover_relative_interval,
    compute_relative_interval,
)
from foe.frequentist.adjustment import run_lin_adjustment
from foe.frequentist.confidence import compute_exact_intervals
from foe.frequentist.engine import run_synthesis
from foe.stats.distributions import norm
from foe.stats.ratio import fieller_interval, mover_log_ratio_interval
from foe.stats.score import score_interval_ratio
from foe.viz import VizEngine

TWO = AlternativeHypothesis.TWO_SIDED
GREATER = AlternativeHypothesis.GREATER
LESS = AlternativeHypothesis.LESS
Z95 = float(norm.ppf(0.975))


def _closed_form_lift(a, b, va, vb, z):
    """Fieller for independent arms written as centre +/- half-width, an
    algebraically separate form of the quadratic's roots."""
    r = a / b
    g = z * z * vb / (b * b)
    half = (z / abs(b)) * math.sqrt((1 - g) * va + r * r * vb)
    centre = (r - 1 + g) / (1 - g)
    return centre - half / (1 - g), centre + half / (1 - g)


# --------------------------------------------------------------------- #
#  Fieller: hand-computed and structural properties
# --------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "a,b,va,vb",
    [
        (0.0345, 0.03, 0.0345 * 0.9655 / 10_000, 0.03 * 0.97 / 10_000),
        (0.024, 0.02, 0.024 * 0.976 / 500, 0.02 * 0.98 / 500),
        (12.5, 10.0, 4.0, 2.5),
    ],
)
def test_fieller_matches_closed_form(a, b, va, vb):
    low, high = compute_relative_interval(a, b, va, vb, alpha=0.05)
    exp_low, exp_high = _closed_form_lift(a, b, va, vb, Z95)
    assert low == pytest.approx(exp_low, rel=1e-12)
    assert high == pytest.approx(exp_high, rel=1e-12)


def test_fieller_hand_computed_case():
    # a = 2, b = 1, var_a = var_b = 0.01, z = 2:
    # A = 1 - 0.04 = 0.96, B/2 = -2, C = 4 - 0.04 = 3.96.
    # Roots = (2 +/- sqrt(4 - 0.96 * 3.96)) / 0.96.
    r = fieller_interval(2.0, 1.0, 0.01, 0.01, 0.0, 2.0)
    root = math.sqrt(4 - 0.96 * 3.96)
    assert r.bounded
    assert r.low == pytest.approx((2 - root) / 0.96, rel=1e-14)
    assert r.high == pytest.approx((2 + root) / 0.96, rel=1e-14)


def test_fieller_unbounded_when_control_not_significant():
    # b^2 = 1e-4 < z^2 * var_b = 3.84 * 1e-4: control indistinguishable from 0.
    r = fieller_interval(0.02, 0.01, 1e-4, 1e-4, 0.0, Z95)
    assert not r.bounded
    assert compute_relative_interval(0.02, 0.01, 1e-4, 1e-4) == (-math.inf, math.inf)


def test_fieller_covariance_term():
    # Positive covariance between the arms narrows the interval.
    independent = compute_relative_interval(1.2, 1.0, 0.01, 0.01, cov=0.0)
    correlated = compute_relative_interval(1.2, 1.0, 0.01, 0.01, cov=0.008)
    assert (correlated[1] - correlated[0]) < (independent[1] - independent[0])


def test_fieller_is_invariant_to_swapping_arms():
    a, b, va, vb = 0.04, 0.03, 2e-6, 1.5e-6
    low, high = compute_relative_interval(a, b, va, vb)
    s_low, s_high = compute_relative_interval(b, a, vb, va)
    assert s_low == pytest.approx(1 / (1 + high) - 1, rel=1e-10)
    assert s_high == pytest.approx(1 / (1 + low) - 1, rel=1e-10)


def test_fieller_is_scale_invariant():
    base = compute_relative_interval(0.04, 0.03, 2e-6, 1.5e-6, cov=1e-7)
    scaled = compute_relative_interval(4e6, 3e6, 2e10, 1.5e10, cov=1e9)
    assert scaled == pytest.approx(base, rel=1e-9)


def test_one_sided_bounds_use_one_sided_level():
    args = (0.0345, 0.03, 0.0345 * 0.9655 / 10_000, 0.03 * 0.97 / 10_000)
    two_at_double_alpha = compute_relative_interval(*args, alpha=0.10)
    greater = compute_relative_interval(*args, alpha=0.05, alternative=GREATER)
    less = compute_relative_interval(*args, alpha=0.05, alternative=LESS)
    assert greater == (pytest.approx(two_at_double_alpha[0]), math.inf)
    assert less == (-math.inf, pytest.approx(two_at_double_alpha[1]))


def test_undefined_cases_return_none():
    assert compute_relative_interval(0.03, 0.0, 1e-6, 0.0) is None
    assert compute_relative_interval(0.0, 0.03, 0.0, 1e-6) is None


def test_negative_variance_raises():
    with pytest.raises(ValueError):
        fieller_interval(1.0, 1.0, -1.0, 0.1, 0.0, Z95)


# --------------------------------------------------------------------- #
#  Agreement with the z-test (the reason Fieller is the default)
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("alternative", [TWO, GREATER, LESS])
def test_relative_interval_excludes_zero_iff_significant(alternative):
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(400):
        n0, n1 = rng.integers(200, 20_000, size=2)
        p0 = rng.uniform(0.01, 0.3)
        c0 = int(rng.binomial(n0, p0))
        c1 = int(rng.binomial(n1, p0 * rng.uniform(0.7, 1.4)))
        if min(c0, c1) == 0:
            continue
        data = ExperimentInput(
            visitors=[int(n0), int(n1)], conversions=[c0, c1], alternative=alternative
        )
        r = run_synthesis(data)[0]
        low, high = r.ci_relative
        excludes_zero = not (low <= 0 <= high)
        # Skip numerical ties at the boundary.
        if abs(r.p_value - 0.05) < 1e-9:
            continue
        assert excludes_zero == r.is_significant
        checked += 1
    assert checked > 300


def test_reduction_factor_widens_relative_interval():
    plain = run_synthesis(ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345]))[0]
    scaled = run_synthesis(
        ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345], reduction_factor=2.0)
    )[0]
    assert (scaled.ci_relative[1] - scaled.ci_relative[0]) > (
        plain.ci_relative[1] - plain.ci_relative[0]
    )


# --------------------------------------------------------------------- #
#  run_synthesis edge cases and output
# --------------------------------------------------------------------- #


def test_synthesis_reports_the_score_interval():
    # C1.10: run_synthesis reports the skewness-corrected score interval for the ratio
    # (Laud 2017, A.2), not Fieller's interval on the Wald variances.
    r = run_synthesis(ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345]))[0]
    assert r.ci_relative_method == "scas"
    low, high = score_interval_ratio(345, 10_000, 300, 10_000, Z95)
    assert r.ci_relative == pytest.approx((low - 1, high - 1), rel=1e-12)
    assert r.warning is None


def test_synthesis_challenger_zero_has_a_relative_interval_from_minus_100_percent():
    r = run_synthesis(ExperimentInput(visitors=[1000, 1000], conversions=[20, 0]))[0]
    assert r.ci_relative_method == "scas"
    low, high = r.ci_relative
    assert low == -1.0 and -1.0 < high < 0.0
    assert r.warning is None


def test_synthesis_control_zero_leaves_relative_interval_undefined():
    r = run_synthesis(ExperimentInput(visitors=[1000, 1000], conversions=[0, 5]))[0]
    assert r.uplift is None and r.ci_relative is None
    assert r.warning is None


def test_synthesis_relative_interval_is_bounded_with_an_imprecise_control():
    # Fieller's set was (-inf, inf) here; the score interval is bounded whenever the
    # control has a conversion.
    r = run_synthesis(ExperimentInput(visitors=[200, 200], conversions=[1, 4]))[0]
    low, high = r.ci_relative
    assert -1.0 < low < 0.0 < high < math.inf
    assert r.warning is None


def test_degenerate_warning_text():
    r = run_synthesis(ExperimentInput(visitors=[50, 50], conversions=[50, 0]))[0]
    assert r.is_significant
    assert r.ci_relative[0] == -1.0
    assert r.warning.startswith("Both arms converted at 0% or 100%")
    assert r.warning.endswith("better analysed with an exact test (Boschloo).")


def test_synthesis_degenerate_arms_keep_the_score_intervals():
    r = run_synthesis(ExperimentInput(visitors=[50, 60], conversions=[50, 60]))[0]
    assert r.p_value == 1.0 and not r.is_significant
    assert r.ci_relative_method == "scas"
    low, high = r.ci_relative
    assert low < 0 < high
    assert r.ci_diff[0] < 0 < r.ci_diff[1]
    assert "Both arms" in r.warning


def test_result_json_round_trip():
    r = run_synthesis(ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345]))[0]
    again = FrequentistResult.model_validate_json(r.model_dump_json())
    assert again.ci_relative == pytest.approx(r.ci_relative)
    assert json.loads(r.model_dump_json())["ci_relative_method"] == "scas"


@pytest.mark.parametrize(
    "visitors,conversions,alternative,field",
    [
        ([200, 200], [1, 4], GREATER, "ci_relative"),
        ([10_000, 10_000], [300, 345], GREATER, "ci_diff"),
    ],
)
def test_json_round_trips_infinite_bounds(visitors, conversions, alternative, field):
    # Roadmap A3: infinite bounds are written as the strings "Infinity" /
    # "-Infinity" and read back, so the JSON validates into an equal model.
    r = run_synthesis(
        ExperimentInput(visitors=visitors, conversions=conversions, alternative=alternative)
    )[0]
    assert "Infinity" in json.loads(r.model_dump_json())[field]
    assert FrequentistResult.model_validate_json(r.model_dump_json()) == r


# --------------------------------------------------------------------- #
#  MOVER with Wilson limits
# --------------------------------------------------------------------- #


def test_mover_reproduces_published_worked_example():
    # Zou & Donner (2008), section 3.1: prevalence 6/22 vs 112/841, 95% CI
    # for the risk ratio reported as (0.97, 3.71).
    r = mover_log_ratio_interval(6, 22, 112, 841, alpha=0.05)
    assert round(r.low, 2) == 0.97
    assert round(r.high, 2) == 3.71


def test_mover_relative_interval_and_one_sided():
    two = compute_mover_relative_interval(112, 841, 6, 22, alpha=0.05)
    assert two[0] == pytest.approx(mover_log_ratio_interval(6, 22, 112, 841, 0.05).low - 1)
    wide = compute_mover_relative_interval(112, 841, 6, 22, alpha=0.10)
    greater = compute_mover_relative_interval(112, 841, 6, 22, 0.05, GREATER)
    assert greater == (pytest.approx(wide[0]), math.inf)


@pytest.mark.parametrize("counts", [(0, 50, 5, 50), (5, 50, 0, 50)])
def test_mover_zero_counts_return_none(counts):
    assert compute_mover_relative_interval(*counts) is None


def test_mover_is_invariant_to_swapping_arms():
    r = mover_log_ratio_interval(14, 60, 5, 60, 0.05)
    s = mover_log_ratio_interval(5, 60, 14, 60, 0.05)
    assert s.low == pytest.approx(1 / r.high)
    assert s.high == pytest.approx(1 / r.low)


def test_boschloo_reports_exact_intervals():
    r = BoschlooEngine().run(ExperimentInput(visitors=[60, 60], conversions=[5, 14]))[0]
    assert r.ci_relative_method == "exact_unconditional_score"
    assert r.ci_method == "exact_unconditional_score"
    ci_diff, ci_rel = compute_exact_intervals(5, 60, 14, 60, r.alpha)
    assert r.ci_diff == pytest.approx(ci_diff)
    assert r.ci_relative == pytest.approx(ci_rel)
    assert BoschlooResult.model_validate_json(r.model_dump_json()).ci_relative is not None


# --------------------------------------------------------------------- #
#  Lin's adjustment
# --------------------------------------------------------------------- #


def _lin_frame(seed=3, n=4000, effect=0.4):
    rng = np.random.default_rng(seed)
    variant = np.where(rng.random(n) < 0.5, "control", "treatment")
    pre = rng.normal(10, 2, n)
    y = 5 + 0.8 * pre + effect * (variant == "treatment") + rng.normal(0, 2, n)
    return pd.DataFrame({"variant": variant, "pre": pre, "y": y})


@pytest.mark.parametrize("effect", [0.0, 0.15, 0.4])
def test_lin_relative_interval_agrees_with_test(effect):
    out = run_lin_adjustment(_lin_frame(effect=effect), "y", "pre", control_label="control")[0]
    low, high = out.ci_relative
    assert out.ci_relative_method == "fieller"
    assert (not (low <= 0 <= high)) == out.is_significant
    assert low < out.relative_lift < high


# --------------------------------------------------------------------- #
#  Forest plot
# --------------------------------------------------------------------- #


def test_forest_plot_default_caption_is_unchanged():
    out = VizEngine.get_frequentist_forest_plot(["A"], [0.1], [(0.02, 0.2)])
    assert out["chart_caption"] == (
        "Effect sizes and 95% Confidence Intervals. "
        "1 variant(s) show a statistically significant effect."
    )


def test_forest_plot_uses_alpha_and_handles_missing_interval():
    out = VizEngine.get_frequentist_forest_plot(
        ["A", "B"], [0.1, -0.2], [(0.02, 0.2), None], alpha=0.10
    )
    assert out["chart_caption"].startswith("Effect sizes and 90% Confidence Intervals.")
    assert out["chart_data"][0]["is_significant"] is True
    assert out["chart_data"][1]["error_minus"] is None
