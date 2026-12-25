"""
Region of practical equivalence (roadmap item B4; docs/dev/derivations/metric-roles-rope.md,
section 6 and decisions 9-12).

The statuses by hand, the Bayesian equal-tailed interval, the ROPE in analyze() for every method,
on secondaries and in the plan, and the ROPE rule of the recommendation.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from foe import analyze
from foe.analysis.rope import rope_status
from foe.bayesian import BayesianEngine
from foe.bayesian.draws import equal_tailed, weighted_quantiles
from foe.core.models import (
    AnalysisPlan,
    AnalysisResult,
    EffectScale,
    EvidenceKind,
    MetricEffect,
    MetricSpec,
    RecommendedAction,
    RiskFlag,
    RopeSettings,
    RopeStatus,
    SequentialDataPoint,
    SequentialOptions,
)
from foe.core.models.methods import bayes_level
from foe.schemas import from_json, to_json

ARMS = ["A", "B"]
BIG = [1_000_000, 1_000_000]
ROPE = RopeSettings(low=-0.05, high=0.05)
INSIDE_SIG = [30000, 31000]    # significant, interval about (0.017, 0.050)
INSIDE_NULL = [30000, 30100]   # not significant, interval inside
ABOVE = [30000, 33000]


def effect(low, high):
    return MetricEffect(variant="B", control="A", scale=EffectScale.RELATIVE, ci=(low, high),
                        alpha_side=0.025, field="hand")


def looks(conversions, n=1_000_000, k=4):
    return [SequentialDataPoint(date=dt.date(2026, 1, d + 1), variant_name=v,
                                visitors=n * (d + 1) // k, conversions=x * (d + 1) // k)
            for d in range(k) for v, x in zip(ARMS, conversions)]


# --------------------------------------------------------------------- #
#  Statuses and settings
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("low, high, expected", [
    (0.06, 0.10, RopeStatus.ABOVE_ROPE),
    (-0.10, -0.06, RopeStatus.BELOW_ROPE),
    (-0.04, 0.04, RopeStatus.INSIDE),
    (0.01, 0.04, RopeStatus.INSIDE),         # significant but negligible
    (-0.04, 0.06, RopeStatus.INCONCLUSIVE),
    (-0.06, 0.06, RopeStatus.INCONCLUSIVE),
    # the limits themselves are not past the ROPE
    (0.05, 0.08, RopeStatus.INCONCLUSIVE),
    (-0.05, 0.04, RopeStatus.INCONCLUSIVE),
    (0.02, float("inf"), RopeStatus.INCONCLUSIVE),
])
def test_status_by_hand(low, high, expected):
    assert rope_status(effect(low, high), ROPE) == expected


def test_status_without_interval_is_inconclusive():
    e = MetricEffect(variant="B", control="A", scale=EffectScale.RELATIVE, field="hand")
    assert rope_status(e, ROPE) == RopeStatus.INCONCLUSIVE


@pytest.mark.parametrize("low, high", [(0.0, 0.1), (-0.1, 0.0), (0.1, 0.2),
                                       (-float("inf"), 0.1)])
def test_settings_refuse_limits_that_do_not_straddle_zero(low, high):
    with pytest.raises(ValueError):
        RopeSettings(low=low, high=high)


def test_metric_spec_rope_only_for_secondaries_on_their_scale():
    MetricSpec(name="s", role="secondary", rope=ROPE)
    with pytest.raises(ValueError, match="for secondary metrics"):
        MetricSpec(name="g", role="guardrail", margin=0.1, rope=ROPE)
    with pytest.raises(ValueError, match="scale"):
        MetricSpec(name="s", role="secondary", scale="difference", rope=ROPE)


# --------------------------------------------------------------------- #
#  Bayesian equal-tailed interval
# --------------------------------------------------------------------- #

def test_weighted_quantiles_match_unweighted_and_respect_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200_000)
    w = np.full(x.size, 1 / x.size)
    assert weighted_quantiles(x, w, [0.025, 0.5, 0.975]) == pytest.approx(
        np.quantile(x, [0.025, 0.5, 0.975]), abs=2e-3)
    # Weight 3 on the positive half: P(X <= 0) = 1/4, so the 0.25 quantile is about 0.
    w2 = np.where(x > 0, 3.0, 1.0)
    assert weighted_quantiles(
        x, w2 / w2.sum(), [0.25])[0] == pytest.approx(0.0, abs=5e-3)


def test_equal_tailed_relative_needs_positive_control():
    w = np.full(4, 0.25)
    diff, rel = equal_tailed(np.array([1.0, 2, 3, 4]),
                             np.array([1.0, 1, 1, -1]), w, 0.1)
    assert rel is None and diff[0] < diff[1]


@pytest.mark.parametrize("k", [1, 2])
def test_bayesian_interval_tail_matches_the_ship_level(k):
    variants = ["A"] + [f"V{i}" for i in range(k)]
    r = analyze(variants, [20000] * (k + 1), [600] + [700] * k, method="bayesian",
                options={"seed": 3})
    for c in r.comparisons:
        assert c.ci_tail == pytest.approx(1 - bayes_level(k))
        # P(beat control) >= level exactly when the difference's lower end is above 0.
        assert (c.prob_beat_control >= bayes_level(k)) == (c.ci_diff[0] > 0)
        assert c.ci_relative[0] < c.ci_relative[1]


def test_bayesian_means_report_intervals():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"arm": ["A"] * 400 + ["B"] * 400,
                       "value": np.r_[rng.lognormal(3, 1, 400), rng.lognormal(3.2, 1, 400)]})
    res = BayesianEngine(seed=1).run_mean_analysis(df, "value", "A", group_col="arm")
    assert res[0].ci_tail == pytest.approx(
        0.05) and res[0].ci_relative[0] < res[0].ci_relative[1]


# --------------------------------------------------------------------- #
#  analyze(rope=...)
# --------------------------------------------------------------------- #

def test_fixed_rope_on_both_scales():
    r = analyze(ARMS, BIG, INSIDE_SIG, rope=ROPE)
    assert r.rope.statuses == [
        RopeStatus.INSIDE] and r.rope.alpha == pytest.approx(0.025)
    assert r.rope.effects[0].ci == pytest.approx(r.comparisons[0].ci_relative)
    assert r.analysis_settings.rope == ROPE
    d = analyze(ARMS, BIG, ABOVE, rope={"low": -0.001,
                "high": 0.001, "scale": "difference"})
    assert d.rope.statuses == [RopeStatus.ABOVE_ROPE]
    assert d.rope.effects[0].ci == pytest.approx(d.comparisons[0].ci_diff)
    assert analyze(ARMS, BIG, [33000, 30000], rope=ROPE).rope.statuses == [
                   RopeStatus.BELOW_ROPE]
    assert analyze(ARMS, [2000, 2000], [60, 61], rope=ROPE).rope.statuses == [
        RopeStatus.INCONCLUSIVE]


def test_rope_for_every_method():
    bayes = analyze(ARMS, BIG, INSIDE_NULL, method="bayesian",
                    options={"seed": 1}, rope=ROPE)
    assert bayes.rope.statuses == [
        RopeStatus.INSIDE] and bayes.rope.alpha == pytest.approx(0.05)
    seq = analyze(ARMS, BIG, INSIDE_NULL, method="sequential", looks=looks(INSIDE_NULL),
                  options=SequentialOptions(tau=1e-4),
                  rope={"low": -0.002, "high": 0.002, "scale": "difference"})
    assert seq.rope.statuses == [RopeStatus.INSIDE]
    # Ville's bound: the full level at each end
    assert seq.rope.alpha == pytest.approx(0.05)
    with pytest.raises(ValueError, match="no interval for the relative lift"):
        analyze(ARMS, BIG, INSIDE_NULL, method="sequential", looks=looks(INSIDE_NULL),
                options=SequentialOptions(tau=1e-4), rope=ROPE)
    gsd = analyze(ARMS, BIG, INSIDE_NULL, method="group_sequential", looks=looks(INSIDE_NULL),
                  options={"max_visitors": 2_000_000}, rope=ROPE)
    assert gsd.rope.statuses[0] in (RopeStatus.INSIDE, RopeStatus.INCONCLUSIVE)
    assert gsd.rope.effects[0].field.startswith("comparisons[0].looks[")
    exact = analyze(ARMS, [300, 300], [9, 21], method="exact", rope=ROPE)
    assert exact.rope.statuses == [RopeStatus.INCONCLUSIVE]


def test_secondary_rope_status():
    s = analyze(ARMS, BIG, INSIDE_NULL)
    r = analyze(ARMS, BIG, ABOVE, secondary={"s": s, "t": s},
                metrics=[MetricSpec(name="s", role="secondary", rope=ROPE)])
    assert r.secondary[0].rope_status == [RopeStatus.INSIDE]
    assert r.secondary[1].rope_status is None and r.rope is None


def test_plan_supplies_and_checks_the_rope():
    plan = AnalysisPlan(primary_metric="conv", variants=ARMS, method="fixed",
                        planned_visitors=2_000_000, rope=ROPE)
    r = analyze(ARMS, BIG, INSIDE_SIG, plan=plan)
    assert r.rope.statuses == [RopeStatus.INSIDE] and r.plan_check.follows_plan
    with pytest.raises(ValueError, match="differs from the plan"):
        analyze(ARMS, BIG, INSIDE_SIG, plan=plan, rope={"low": -0.1, "high": 0.1})
    bare = AnalysisPlan(primary_metric="conv", variants=ARMS, method="fixed",
                        planned_visitors=2_000_000)
    late = analyze(ARMS, BIG, INSIDE_SIG, plan=bare, rope=ROPE)
    assert RiskFlag.OPTIONS_CHANGED in late.risk_flags and not late.plan_check.follows_plan
    assert [d.field for d in late.plan_check.deviations] == ["rope"]
    # A plan without a ROPE keeps its hash: the field is left out when empty.
    assert "rope" not in bare.model_dump(exclude_none=True)
    assert bare.plan_hash() == AnalysisPlan(primary_metric="conv", variants=ARMS, method="fixed",
                                            planned_visitors=2_000_000).plan_hash()


def test_result_with_rope_round_trips():
    r = analyze(ARMS, BIG, INSIDE_SIG, rope=ROPE, recommend=True)
    back = from_json("AnalysisResult", to_json(r))
    assert back == r and isinstance(back, AnalysisResult)


# --------------------------------------------------------------------- #
#  The recommendation (decision 11)
# --------------------------------------------------------------------- #

def test_significant_but_inside_is_not_shipped():
    rec = analyze(ARMS, BIG, INSIDE_SIG, rope=ROPE, recommend=True).recommendation
    row = rec.by_variant[0]
    assert rec.action == RecommendedAction.DO_NOT_SHIP and rec.rule_version == "4"
    kinds = {(e.kind, e.field, e.threshold) for e in row.evidence}
    assert (EvidenceKind.ROPE_CI_HIGH, "rope.effects[0].ci[1]", 0.05) in kinds
    assert (EvidenceKind.ROPE_CI_LOW, "rope.effects[0].ci[0]", -0.05) in kinds
    assert "too small to matter" in rec.rationale and "inside the ROPE" in rec.rationale


def test_not_significant_inside_is_practically_equivalent():
    rec = analyze(ARMS, BIG, INSIDE_NULL, rope=ROPE, recommend=True).recommendation
    assert rec.action == RecommendedAction.DO_NOT_SHIP
    assert "Practically equivalent" in rec.rationale
    assert "does not show that it has no effect" not in rec.rationale


def test_above_rope_ships_with_evidence_and_inconclusive_still_ships():
    rec = analyze(ARMS, BIG, ABOVE, rope=ROPE, recommend=True).recommendation
    assert rec.action == RecommendedAction.SHIP and "Above the ROPE" in rec.rationale
    assert EvidenceKind.ROPE_CI_LOW in {e.kind for e in rec.by_variant[0].evidence}
    wide = analyze(ARMS, BIG, INSIDE_SIG, rope={
                   "low": -0.03, "high": 0.03}, recommend=True)
    assert wide.rope.statuses == [RopeStatus.INCONCLUSIVE]
    assert wide.recommendation.action == RecommendedAction.SHIP
    assert "Not shown above the ROPE" in wide.recommendation.rationale


def test_rope_never_overrides_a_hold_and_without_rope_nothing_changes():
    held = analyze(ARMS, BIG, INSIDE_SIG, rope=ROPE, recommend=True, look_id="day 3")
    assert held.recommendation.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    plain = analyze(ARMS, BIG, INSIDE_SIG, recommend=True).recommendation
    assert plain.action == RecommendedAction.SHIP


def test_bayesian_continue_inside_becomes_do_not_ship():
    r = analyze(ARMS, BIG, [30000, 30150], method="bayesian", options={"seed": 1}, rope=ROPE,
                recommend=True)
    assert r.rope.statuses == [RopeStatus.INSIDE]
    assert r.recommendation.action == RecommendedAction.DO_NOT_SHIP


def test_one_sided_rope_is_explained():
    r = analyze(ARMS, BIG, ABOVE, options={
                "alternative": "greater"}, rope=ROPE, recommend=True)
    assert r.rope.effects[0].ci[1] == float("inf")
    assert "one-sided" in r.recommendation.rationale


def test_rope_then_guardrails():
    guard = MetricSpec(name="ret", role="guardrail", margin=0.05)
    r = analyze(ARMS, BIG, ABOVE, rope=ROPE, recommend=True,
                guardrails={"ret": analyze(ARMS, [2000, 2000], [100, 99])}, metrics=[guard])
    assert r.recommendation.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    assert "Above the ROPE" in r.recommendation.rationale
