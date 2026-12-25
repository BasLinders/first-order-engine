"""
The region of practical equivalence (roadmap item B4; docs/dev/derivations/metric-roles-rope.md,
section 6 and decisions 9-12).

Each status by hand, the interval read from every method, the equal-tailed posterior interval,
the plan, secondary metrics, and the ROPE rule of the recommendation.
"""

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from foe import analyze
from foe.analysis.metrics import rope_status
from foe.bayesian import BayesianEngine
from foe.bayesian.draws import credible_level, equal_tailed, weighted_quantiles
from foe.core.models import (
    AnalysisPlan,
    EffectScale,
    EvidenceKind,
    GroupSequentialOptions,
    MetricEffect,
    MetricSpec,
    RecommendedAction,
    RopeSettings,
    RopeStatus,
    SequentialDataPoint,
    SequentialOptions,
)
from foe.schemas import from_json, to_json

ARMS = ["A", "B"]
ROPE = {"low": -0.02, "high": 0.02}
S = RopeStatus
A = RecommendedAction


def effect(low, high, variant="B"):
    return MetricEffect(variant=variant, control="A", scale=EffectScale.RELATIVE,
                        ci=(low, high), alpha_side=0.025, field="hand")


def looks(conversions, n, variants=ARMS, k=4):
    return [
        SequentialDataPoint(date=dt.date(2026, 1, d + 1), variant_name=v,
                            visitors=n * (d + 1) // k, conversions=x * (d + 1) // k)
        for d in range(k) for v, x in zip(variants, conversions)
    ]


# --------------------------------------------------------------------- #
#  Statuses by hand
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("ci, status", [
    ((0.03, 0.08), S.ABOVE_ROPE),
    ((-0.09, -0.021), S.BELOW_ROPE),
    ((-0.01, 0.015), S.INSIDE),
    ((0.001, 0.019), S.INSIDE),          # significant but negligible
    ((-0.01, 0.03), S.INCONCLUSIVE),
    ((-0.05, 0.05), S.INCONCLUSIVE),
    ((0.02, 0.05), S.INCONCLUSIVE),      # touching the limit is not beyond it
    ((-0.02, 0.01), S.INCONCLUSIVE),     # nor strictly within
    ((0.025, math.inf), S.ABOVE_ROPE),   # one-sided: an open end
    ((-0.01, math.inf), S.INCONCLUSIVE),  # one-sided: never inside
])
def test_status_by_hand(ci, status):
    assert rope_status(effect(*ci), -0.02, 0.02) == status


def test_status_without_interval_is_inconclusive():
    e = MetricEffect(variant="B", control="A", scale=EffectScale.RELATIVE, field="hand")
    assert rope_status(e, -0.02, 0.02) == S.INCONCLUSIVE


@pytest.mark.parametrize("low, high", [(0.0, 0.02), (-0.02, 0.0), (0.01, 0.02),
                                       (-0.02, -0.01), (-math.inf, 0.02), (-0.02, math.nan)])
def test_rope_limits_refused(low, high):
    with pytest.raises(ValueError, match="low < 0 < high"):
        RopeSettings(low=low, high=high)
    with pytest.raises(ValueError, match="low < 0 < high"):
        MetricSpec(name="s", role="secondary", rope=(low, high))


def test_rope_only_on_secondaries():
    with pytest.raises(ValueError, match="takes no rope"):
        MetricSpec(name="g", role="guardrail", margin=0.1, rope=(-0.01, 0.01))
    assert RopeSettings(low=-0.01, high=0.02).scale == EffectScale.RELATIVE


# --------------------------------------------------------------------- #
#  The interval of each method
# --------------------------------------------------------------------- #

def test_fixed_reads_ci_relative_and_ci_diff():
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], rope=ROPE)
    c = r.comparisons[0]
    assert r.rope.effects[0].ci == pytest.approx(c.ci_relative)
    assert r.rope.effects[0].field == "comparisons[0].ci_relative"
    assert r.rope.statuses == [S.INSIDE] and c.is_significant
    assert r.analysis_settings.rope == RopeSettings(**ROPE)
    d = analyze(ARMS, [5_000_000] * 2, [150000, 151500],
                rope={"low": -0.001, "high": 0.001, "scale": "difference"})
    assert d.rope.effects[0].ci == pytest.approx(d.comparisons[0].ci_diff)
    assert d.rope.scale == EffectScale.DIFFERENCE


def test_exact_reads_its_interval():
    r = analyze(ARMS, [300, 300], [9, 30], method="exact", rope=ROPE)
    assert r.rope.effects[0].ci == pytest.approx(r.comparisons[0].ci_relative)
    assert r.rope.statuses == [S.ABOVE_ROPE]


def test_bayesian_reads_the_equal_tailed_interval():
    r = analyze(["A", "B", "C"], [200_000] * 3, [6000, 6600, 6010], method="bayesian",
                rope=ROPE, options={"seed": 3})
    for i, c in enumerate(r.comparisons):
        assert c.credible_level == pytest.approx(0.95 ** 0.5)
        assert r.rope.effects[i].ci == pytest.approx(c.ci_relative)
        assert r.rope.effects[i].alpha_side == pytest.approx((1 - c.credible_level) / 2)
    assert r.rope.statuses[0] == S.ABOVE_ROPE


def test_sequential_reads_the_always_valid_interval_on_the_difference():
    n = 2_000_000
    r = analyze(ARMS, [n] * 2, [60000, 60050], method="sequential", looks=looks([60000, 60050], n),
                options=SequentialOptions(tau=1e-4),
                rope={"low": -0.002, "high": 0.002, "scale": "difference"})
    look = r.comparisons[0].looks[-1]
    assert r.rope.effects[0].ci == pytest.approx((look.ci_diff_low, look.ci_diff_high))
    assert r.rope.statuses == [S.INSIDE]
    with pytest.raises(ValueError, match="relative lift"):
        analyze(ARMS, [n] * 2, [60000, 60050], method="sequential",
                looks=looks([60000, 60050], n), options=SequentialOptions(tau=1e-4), rope=ROPE)


def test_group_sequential_reads_the_repeated_interval():
    n = 2_000_000
    r = analyze(ARMS, [n] * 2, [60000, 60050], method="group_sequential",
                looks=looks([60000, 60050], n),
                options=GroupSequentialOptions(max_visitors=8_000_000), rope=ROPE)
    look = r.comparisons[0].looks[-1]
    assert r.rope.effects[0].ci == pytest.approx((look.ci_relative_low, look.ci_relative_high))
    assert r.rope.statuses == [S.INSIDE]


def test_one_sided_primary_is_never_inside():
    r = analyze(ARMS, [5_000_000] * 2, [150000, 150100], rope=ROPE,
                options={"alternative": "greater"})
    assert math.isinf(r.rope.effects[0].ci[1])
    assert r.rope.statuses == [S.INCONCLUSIVE]


# --------------------------------------------------------------------- #
#  The equal-tailed posterior interval
# --------------------------------------------------------------------- #

def test_weighted_quantiles():
    v = np.arange(1.0, 11.0)
    # Equal weights: the Hazen quantile, (k - 1/2) / n at the k-th value.
    assert weighted_quantiles(v, np.ones(10), (0.05, 0.5, 0.95)) == pytest.approx((1, 5.5, 10))
    # A weight of 0 or a value that is not finite is left out.
    w = np.r_[np.ones(10), 0.0, 1.0]
    vv = np.r_[v, 1e9, np.inf]
    assert weighted_quantiles(vv, w, (0.5,)) == pytest.approx((5.5,))
    # Weights act as repeated draws.
    assert weighted_quantiles(np.array([0.0, 1.0]), np.array([3.0, 1.0]), (0.375,)) == \
        pytest.approx((0.0,))
    assert equal_tailed(np.array([1.0]), np.array([0.0]), 0.95) is None
    assert credible_level(1) == 0.95 and credible_level(3) == pytest.approx(0.95 ** (1 / 3))


def test_posterior_interval_matches_beta_quantiles_with_a_wide_lift_prior():
    """With a lift prior that is nearly flat the posterior is the product of the arms' Beta
    posteriors; the interval of the difference agrees with a direct draw of them."""
    from foe.bayesian import LiftPrior
    data = dict(visitors=[4000, 4000], conversions=[120, 150], labels=ARMS)
    from foe.core.models import ExperimentInput
    r = BayesianEngine().run_probability_analysis(
        ExperimentInput(**data), lift_prior=LiftPrior(mean_log_lift=0.0, std_log_lift=50.0),
        n_samples=400_000, seed=5,
    )[0]
    rng = np.random.default_rng(11)
    p0 = rng.beta(121, 3881, 2_000_000)
    p1 = rng.beta(151, 3851, 2_000_000)
    lo, hi = np.quantile(p1 - p0, [0.025, 0.975])
    assert r.ci_diff == pytest.approx((lo, hi), abs=4e-4)
    lo, hi = np.quantile(p1 / p0 - 1, [0.025, 0.975])
    assert r.ci_relative == pytest.approx((lo, hi), abs=1e-2)


def test_bayesian_means_report_the_interval():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "experience_variant_label": ["A"] * 3000 + ["B"] * 3000,
        "revenue": np.r_[rng.lognormal(3.0, 1.0, 3000), rng.lognormal(3.1, 1.0, 3000)],
    })
    r = BayesianEngine().run_mean_analysis(df, "revenue", "A", seed=1)[0]
    means = df.groupby("experience_variant_label")["revenue"].mean()
    lo, hi = r.ci_relative
    assert lo < means["B"] / means["A"] - 1 < hi and r.credible_level == 0.95
    assert r.ci_diff[0] < r.ci_diff[1]


# --------------------------------------------------------------------- #
#  Plan and secondaries
# --------------------------------------------------------------------- #

def plan(**kw):
    return AnalysisPlan(primary_metric="conversion", variants=ARMS, method="fixed",
                        planned_visitors=10_000_000, **kw)


def test_rope_from_the_plan():
    p = plan(rope=RopeSettings(**ROPE))
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], plan=p)
    assert r.rope.statuses == [S.INSIDE] and r.plan_check.follows_plan
    with pytest.raises(ValueError, match="differs from the plan"):
        analyze(ARMS, [5_000_000] * 2, [150000, 151500], plan=p,
                rope={"low": -0.05, "high": 0.05})


def test_rope_added_to_a_plan_without_one_is_recorded():
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], plan=plan(), rope=ROPE)
    row = [d for d in r.plan_check.deviations if d.field == "rope"]
    assert row and row[0].planned is None and row[0].flag is None
    assert not r.plan_check.follows_plan


def test_plan_hash_unchanged_without_a_rope():
    assert "rope" not in plan().canonical()
    assert "rope" in plan(rope=RopeSettings(**ROPE)).canonical()


def test_secondary_rope_in_the_metric_direction():
    primary = analyze(ARMS, [20000] * 2, [600, 700])
    bounce = analyze(ARMS, [5_000_000] * 2, [150000, 148500])  # 1% fewer bounces
    spec = MetricSpec(name="bounce", role="secondary", direction="lower_is_better",
                      rope=(-0.005, 0.03))
    r = analyze(ARMS, [20000] * 2, [600, 700], secondary={"bounce": bounce}, metrics=[spec])
    m = r.secondary[0]
    low, high = bounce.comparisons[0].ci_relative
    assert m.effects[0].ci == pytest.approx((-high, -low))
    assert m.rope == (-0.005, 0.03) and m.rope_status == [S.INSIDE]
    assert primary.secondary == [] and r.rope is None
    plain = analyze(ARMS, [20000] * 2, [600, 700], secondary={"bounce": bounce})
    assert plain.secondary[0].rope_status is None


def test_json_round_trip():
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], rope=ROPE, recommend=True)
    back = from_json("AnalysisResult", to_json(r))
    assert back == r


# --------------------------------------------------------------------- #
#  The recommendation (decision 11)
# --------------------------------------------------------------------- #

def kinds(row):
    return [e.kind for e in row.evidence]


def test_significant_but_inside_is_not_shipped():
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], rope=ROPE, recommend=True)
    rec = r.recommendation
    assert rec.action == A.DO_NOT_SHIP and rec.rule_version == "4"
    assert "too small to matter" in rec.rationale
    assert "within the region of practical equivalence" in rec.rationale
    row = rec.by_variant[0]
    assert EvidenceKind.ROPE_STATUS in kinds(row)
    low = next(e for e in row.evidence if e.kind == EvidenceKind.ROPE_CI_LOW)
    high = next(e for e in row.evidence if e.kind == EvidenceKind.ROPE_CI_HIGH)
    assert (low.value, low.threshold, low.field) == (
        r.rope.effects[0].ci[0], -0.02, "rope.effects[0].ci[0]")
    assert (high.value, high.threshold) == (r.rope.effects[0].ci[1], 0.02)
    # Without a ROPE the same data ship.
    assert analyze(ARMS, [5_000_000] * 2, [150000, 151500],
                   recommend=True).recommendation.action == A.SHIP


def test_non_significant_inside_is_practically_equivalent():
    r = analyze(ARMS, [2_000_000] * 2, [60000, 60050], rope=ROPE, recommend=True)
    rec = r.recommendation
    assert rec.action == A.DO_NOT_SHIP
    assert "practically equivalent" in rec.rationale
    assert "no benefit was shown" not in rec.rationale


def test_above_and_inconclusive_keep_the_action():
    r = analyze(ARMS, [200_000] * 2, [6000, 6600], rope=ROPE, recommend=True)
    assert r.rope.statuses == [S.ABOVE_ROPE] and r.recommendation.action == A.SHIP
    assert "lies above it" in r.recommendation.rationale
    r = analyze(ARMS, [2_000_000] * 2, [60000, 61000], rope=ROPE, recommend=True)
    assert r.rope.statuses == [S.INCONCLUSIVE] and r.recommendation.action == A.SHIP


def test_harm_inside_keeps_the_action():
    r = analyze(ARMS, [5_000_000] * 2, [151500, 150000], rope=ROPE, recommend=True)
    row = r.recommendation.by_variant[0]
    assert r.rope.statuses == [S.INSIDE] and row.harm_shown and row.action == A.DO_NOT_SHIP
    assert "harm shown" in r.recommendation.rationale


def test_sequential_methods_stop_for_equivalence():
    n = 2_000_000
    r = analyze(ARMS, [n] * 2, [60000, 60050], method="group_sequential",
                looks=looks([60000, 60050], n),
                options=GroupSequentialOptions(max_visitors=8_000_000), rope=ROPE, recommend=True)
    assert r.comparisons[0].looks[-1].status.value == "continue"
    assert r.recommendation.action == A.DO_NOT_SHIP
    b = analyze(ARMS, [n] * 2, [60000, 60050], method="bayesian", rope=ROPE, recommend=True,
                options={"seed": 3})
    assert 0.1 < b.comparisons[0].prob_beat_control < 0.95
    assert b.rope.statuses == [S.INSIDE] and b.recommendation.action == A.DO_NOT_SHIP


def test_not_applied_when_the_primary_holds_every_challenger():
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], rope=ROPE, recommend=True,
                look_id="day 3")
    row = r.recommendation.by_variant[0]
    assert row.action == A.CONTINUE_COLLECTING_DATA
    assert EvidenceKind.ROPE_STATUS not in kinds(row)


def test_rope_before_guardrails():
    """A ship turned do_not_ship by the ROPE is not held by an inconclusive guardrail."""
    guard = analyze(ARMS, [20000] * 2, [600, 590])
    spec = MetricSpec(name="g", role="guardrail", margin=0.01)
    r = analyze(ARMS, [5_000_000] * 2, [150000, 151500], rope=ROPE, recommend=True,
                guardrails={"g": guard}, metrics=[spec])
    assert r.guardrails[0].outcomes[0].value == "inconclusive"
    assert r.recommendation.action == A.DO_NOT_SHIP
