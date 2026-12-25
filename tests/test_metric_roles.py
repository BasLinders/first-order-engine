"""
Secondary and guardrail metrics (roadmap item B3; docs/dev/derivations/metric-roles-rope.md).

Hand-computed corrections, reading every result kind, direction, the guardrail outcomes, the
analyze() integration with and without a plan, and the guardrail rule of the recommendation.
"""

import datetime as dt
import math

import numpy as np
import pytest

from foe import analyze
from foe.analysis.metrics import oriented, outcome, read
from foe.continuous import ContinuousMetricEngine
from foe.core.models import (
    AnalysisPlan,
    AnalysisResult,
    ContinuousMetricConfig,
    Correction,
    EffectScale,
    EvidenceKind,
    GroupSequentialOptions,
    GuardrailOutcome,
    MetricDirection,
    MetricEffect,
    MetricSpec,
    RecommendedAction,
    RiskFlag,
    SequentialDataPoint,
    SequentialOptions,
)
from foe.schemas import from_json, to_json
from foe.stats.multiple_testing import benjamini_hochberg, benjamini_yekutieli, e_bh, holm

ARMS = ["A", "B"]
N = [20000, 20000]


def fixed(conversions, variants=ARMS, visitors=None, **kw):
    return analyze(variants, visitors or [20000] * len(variants), conversions, **kw)


def guard(name, margin, **kw):
    return MetricSpec(name=name, role="guardrail", margin=margin, **kw)


def looks(variants, conversions, n=20000, k=4):
    return [
        SequentialDataPoint(date=dt.date(2026, 1, d + 1), variant_name=v,
                            visitors=n * (d + 1) // k, conversions=x * (d + 1) // k)
        for d in range(k) for v, x in zip(variants, conversions)
    ]


def effect(variant, low, high, p=None, scale=EffectScale.DIFFERENCE, e=None, control="A"):
    return MetricEffect(variant=variant, control=control, scale=scale, ci=(low, high),
                        alpha_side=0.025, p_value=p, e_value=e, field="hand")


# --------------------------------------------------------------------- #
#  Corrections, by hand
# --------------------------------------------------------------------- #

P = [0.01, 0.04, 0.03, 0.005, 0.20]


def test_holm_by_hand():
    # Sorted: 0.005, 0.01, 0.03, 0.04, 0.20 times 5, 4, 3, 2, 1 = 0.025, 0.04, 0.09, 0.08, 0.20;
    # running maximum 0.025, 0.04, 0.09, 0.09, 0.20.
    assert holm(P) == pytest.approx([0.04, 0.09, 0.09, 0.025, 0.20])


def test_benjamini_hochberg_by_hand():
    # m p / rank: 0.025, 0.025, 0.05, 0.05, 0.20; running minimum from the largest.
    assert benjamini_hochberg(P) == pytest.approx([0.025, 0.05, 0.05, 0.025, 0.20])


def test_benjamini_yekutieli_is_bh_times_harmonic_sum():
    harmonic = 1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5
    expected = np.minimum(np.array([0.025, 0.05, 0.05, 0.025, 0.20]) * harmonic, 1.0)
    assert benjamini_yekutieli(P) == pytest.approx(expected)


def test_e_bh_by_hand_and_as_bh_on_inverse():
    e = [100.0, 25.0, 4.0, 1.0, 0.0]
    # Ranks by e (largest first) 1..5; K / (k e_[k]) = 0.05, 0.1, 0.4167, 1.25, inf; running
    # minimum from the last: 0.05, 0.1, 0.4167, 1, 1.
    assert e_bh(e) == pytest.approx([0.05, 0.1, 5 / 12, 1.0, 1.0])
    assert e_bh(e[:4]) == pytest.approx(benjamini_hochberg([1 / x for x in e[:4]]))
    with pytest.raises(ValueError, match="non-negative"):
        e_bh([1.0, -1.0])


def test_corrections_leave_nan_out_and_handle_ties():
    p = [0.01, np.nan, 0.01, 0.5]
    out = holm(p)
    assert math.isnan(out[1])
    assert out[[0, 2, 3]] == pytest.approx([0.03, 0.03, 0.5])
    assert all(math.isnan(x) for x in holm([np.nan, np.nan]))
    assert holm([0.3]) == pytest.approx([0.3])


# --------------------------------------------------------------------- #
#  Reading results
# --------------------------------------------------------------------- #

def test_read_fixed_result_on_both_scales():
    r = fixed([600, 700])
    diff = read(r, EffectScale.DIFFERENCE, "m").effects[0]
    rel = read(r, EffectScale.RELATIVE, "m").effects[0]
    c = r.comparisons[0]
    assert diff.ci == pytest.approx(c.ci_diff) and diff.field == "comparisons[0].ci_diff"
    assert diff.estimate == pytest.approx(700 / 20000 - 600 / 20000)
    assert rel.ci == pytest.approx(c.ci_relative) and rel.estimate == pytest.approx(c.uplift)
    assert diff.alpha_side == pytest.approx(0.025) and diff.p_value == c.p_value
    # A plain list of comparisons reads the same, without the arms for the estimate.
    listed = read(list(r.comparisons), EffectScale.DIFFERENCE, "m").effects[0]
    assert listed.ci == diff.ci and listed.estimate is None


def test_read_three_arms_uses_the_corrected_level():
    r = fixed([600, 700, 620], variants=["A", "B", "C"])
    source = read(r, EffectScale.DIFFERENCE, "m")
    assert source.effects[0].alpha_side == pytest.approx(
        r.analysis_settings.alpha_per_comparison / 2)


def test_read_exact_and_bayesian():
    ex = analyze(ARMS, [300, 300], [9, 21], method="exact")
    e = read(ex, EffectScale.DIFFERENCE, "m").effects[0]
    assert e.estimate == pytest.approx(ex.comparisons[0].absolute_diff)
    bayes = analyze(ARMS, N, [600, 700], method="bayesian", options={"seed": 1})
    b = read(bayes, EffectScale.RELATIVE, "m")
    c = bayes.comparisons[0]
    # The equal-tailed posterior interval (B4), each tail (1 - credible_level) / 2; no p-value.
    assert b.effects[0].ci == pytest.approx(c.ci_relative) and b.effects[0].p_value is None
    assert b.effects[0].alpha_side == pytest.approx((1 - c.credible_level) / 2) and b.alpha is None
    # A result written before B4 has no interval, so its effect has none.
    old = bayes.model_copy(update={"comparisons": [c.model_copy(update={"ci_relative": None})]})
    assert read(old, EffectScale.RELATIVE, "m").effects[0].ci is None


def test_read_sequential_and_group_sequential():
    seq = analyze(ARMS, N, [600, 700], method="sequential", looks=looks(ARMS, [600, 700]),
                  options=SequentialOptions(tau=0.0001))
    e = read(seq, EffectScale.DIFFERENCE, "m").effects[0]
    look = seq.comparisons[0].looks[-1]
    assert e.ci == pytest.approx((look.ci_diff_low, look.ci_diff_high))
    assert e.e_value == pytest.approx(math.exp(look.llr))
    assert e.p_value == look.always_valid_p_value
    # Ville's bound holds for each end of the always-valid interval, not alpha / 2.
    assert e.alpha_side == pytest.approx(seq.analysis_settings.alpha_per_comparison)
    with pytest.raises(ValueError, match="relative lift"):
        read(seq, EffectScale.RELATIVE, "m")

    gsd = analyze(ARMS, N, [600, 700], method="group_sequential",
                  looks=looks(ARMS, [600, 700]), options=GroupSequentialOptions(max_visitors=40000))
    g = read(gsd, EffectScale.RELATIVE, "m").effects[0]
    assert g.p_value == gsd.comparisons[0].repeated_p_value and g.e_value is None
    assert g.alpha_side == pytest.approx(gsd.analysis_settings.alpha_per_comparison / 2)
    one = analyze(ARMS, N, [600, 700], method="group_sequential", looks=looks(ARMS, [600, 700]),
                  options=GroupSequentialOptions(max_visitors=40000, alternative="greater"))
    s = read(one, EffectScale.DIFFERENCE, "m")
    assert s.one_sided and s.effects[0].alpha_side == pytest.approx(
        one.analysis_settings.alpha_per_comparison)


def _revenue(arms, lognormal=True):
    """The first seed whose data take the route asked for (the lognormality check is random)."""
    import pandas as pd
    config = ContinuousMetricConfig(kpi="revenue", group_col="variant", unit="per_visitor",
                                    control_label=arms[0])
    for seed in range(1, 50):
        rng = np.random.default_rng(seed)
        rows = []
        for arm in arms:
            buy = rng.random(4000) < 0.05
            spend = (rng.lognormal(3.5, 0.8, 4000) if lognormal
                     else 30 * (1 + rng.pareto(2.5, 4000)))
            rows += [{"variant": arm, "revenue": v} for v in np.where(buy, spend, 0.0)]
        result = ContinuousMetricEngine.run_comparison_suite(pd.DataFrame(rows), config)
        if bool(result.mean_comparisons) == lognormal:
            return result
    raise AssertionError("no seed gave the route")


def test_read_continuous_result():
    two = _revenue(["A", "B"])
    assert two.mean_comparisons, "the lognormal route reports mean_comparisons"
    e = read(two, EffectScale.RELATIVE, "rev").effects[0]
    m = two.mean_comparisons[0]
    assert e.ci == pytest.approx((m.ratio_ci_low - 1, m.ratio_ci_high - 1))
    assert e.p_value == two.p_value and e.alpha_side == pytest.approx(0.025)
    three = read(_revenue(["A", "B", "C"]), EffectScale.DIFFERENCE, "rev")
    assert all(x.p_value is None for x in three.effects)  # a global test with 3 arms
    with pytest.raises(ValueError, match="no effect per challenger"):
        read(_revenue(["A", "B"], lognormal=False), EffectScale.DIFFERENCE, "rev")


def test_read_refuses_unknown_and_mixed_scale():
    with pytest.raises(ValueError, match="cannot read"):
        read({"p": 0.1}, EffectScale.RELATIVE, "m")
    with pytest.raises(ValueError, match="not on the relative scale"):
        read([effect("B", -0.1, 0.1)], EffectScale.RELATIVE, "m")


def test_direction_turns_the_effect_around():
    e = effect("B", -0.02, 0.05).model_copy(update={"estimate": 0.01})
    flipped = oriented(e, MetricDirection.LOWER_IS_BETTER)
    assert flipped.ci == (-0.05, 0.02) and flipped.estimate == -0.01
    assert oriented(e, MetricDirection.HIGHER_IS_BETTER) is e


@pytest.mark.parametrize("low,high,expected", [
    (-0.04, 0.03, GuardrailOutcome.NON_INFERIOR),
    (-0.09, -0.06, GuardrailOutcome.REGRESSED),
    (-0.07, 0.01, GuardrailOutcome.INCONCLUSIVE),
    (-0.05, 0.01, GuardrailOutcome.INCONCLUSIVE),  # on the margin: not above it
])
def test_guardrail_outcome(low, high, expected):
    assert outcome(effect("B", low, high), 0.05) == expected


# --------------------------------------------------------------------- #
#  analyze(): secondary metrics
# --------------------------------------------------------------------- #

def test_secondary_family_is_corrected_over_metrics_and_challengers():
    v = ["A", "B", "C"]
    s1, s2 = fixed([300, 345, 310], v), fixed([1000, 1060, 990], v)
    r = fixed([600, 700, 620], v, secondary={"s1": s1, "s2": s2})
    raw = [c.p_value for s in (s1, s2) for c in s.comparisons]
    adjusted = [p for m in r.secondary for p in m.adjusted_p_values]
    assert adjusted == pytest.approx(list(holm(raw)))
    assert r.analysis_settings.metric_correction == Correction.HOLM
    assert [m.significant for m in r.secondary] == [
        [p <= 0.05 for p in m.adjusted_p_values] for m in r.secondary]
    bh = fixed([600, 700, 620], v, secondary={"s1": s1, "s2": s2},
               metric_correction="benjamini_hochberg")
    assert [p for m in bh.secondary for p in m.adjusted_p_values] == pytest.approx(
        list(benjamini_hochberg(raw)))
    none = fixed([600, 700, 620], v, secondary={"s1": s1}, metric_correction="none")
    assert none.secondary[0].adjusted_p_values == [c.p_value for c in s1.comparisons]


def test_secondary_e_bh_on_sequential_results():
    seq = [analyze(ARMS, N, x, method="sequential", looks=looks(ARMS, x),
                   options=SequentialOptions(tau=0.0001)) for x in ([600, 700], [300, 310])]
    r = analyze(ARMS, N, [600, 700], method="sequential", looks=looks(ARMS, [600, 700]),
                options=SequentialOptions(tau=0.0001),
                secondary={"a": seq[0], "b": seq[1]}, metric_correction="e_bh",
                metrics=[MetricSpec(name=n, role="secondary", scale="difference") for n in "ab"])
    e = [math.exp(s.comparisons[0].looks[-1].llr) for s in seq]
    assert [m.adjusted_p_values[0] for m in r.secondary] == pytest.approx(list(e_bh(e)))
    with pytest.raises(ValueError, match="e-value"):
        fixed([600, 700], secondary={"s": fixed([300, 330])}, metric_correction="e_bh")


def test_secondary_without_p_value_is_reported_untested():
    bayes = analyze(ARMS, N, [300, 330], method="bayesian", options={"seed": 2})
    r = fixed([600, 700], secondary={"b": bayes, "s": fixed([300, 360])})
    assert r.secondary[0].adjusted_p_values == [None] and r.secondary[0].significant == [None]
    assert r.secondary[1].adjusted_p_values[0] == pytest.approx(
        r.secondary[1].effects[0].p_value)  # a family of one


def test_secondary_refusals():
    with pytest.raises(ValueError, match="one-sided"):
        fixed([600, 700], secondary={"s": fixed([300, 330], options={"alternative": "greater"})})
    with pytest.raises(ValueError, match="challengers"):
        fixed([600, 700], secondary={"s": fixed([300, 330, 310], ["A", "B", "C"])})
    with pytest.raises(ValueError, match="compares against"):
        fixed([600, 700], secondary={"s": fixed([300, 330], ["Z", "B"])})
    with pytest.raises(ValueError, match="above the primary"):
        fixed([600, 700], secondary={"s": fixed([300, 330], alpha=0.1)})
    with pytest.raises(ValueError, match="no secondary metrics|none were given"):
        fixed([600, 700], metric_correction="holm")
    with pytest.raises(ValueError, match="not a correction across metrics"):
        fixed([600, 700], secondary={"s": fixed([300, 330])}, metric_correction="sidak")
    with pytest.raises(ValueError, match="both secondary and guardrail"):
        fixed([600, 700], secondary={"s": fixed([300, 330])},
              guardrails={"s": fixed([300, 330])}, metrics=[guard("s", 0.1)])


# --------------------------------------------------------------------- #
#  analyze(): guardrails
# --------------------------------------------------------------------- #

def test_guardrail_outcomes_and_direction():
    # Refunds are lower-is-better: the challenger's higher refund rate is harm.
    refunds = fixed([400, 600])
    r = fixed([600, 700], guardrails={"refunds": refunds},
              metrics=[guard("refunds", 0.10, direction="lower_is_better")])
    g = r.guardrails[0]
    raw = refunds.comparisons[0].ci_relative
    assert g.effects[0].ci == pytest.approx((-raw[1], -raw[0]))
    assert g.outcomes == [GuardrailOutcome.REGRESSED] and g.harm_shown == [True]
    assert g.alpha == pytest.approx(0.025)
    assert r.analysis_settings.guardrail_alpha == pytest.approx(0.025)
    ok = fixed([600, 700], guardrails={"refunds": fixed([4000, 3950], visitors=[200000] * 2)},
               metrics=[guard("refunds", 0.10, direction="lower_is_better")])
    assert ok.guardrails[0].outcomes == [GuardrailOutcome.NON_INFERIOR]
    assert RiskFlag.GUARDRAIL_INCONCLUSIVE not in ok.risk_flags


def test_guardrail_refusals():
    with pytest.raises(ValueError, match="needs a MetricSpec"):
        fixed([600, 700], guardrails={"g": fixed([300, 330])})
    with pytest.raises(ValueError, match="needs a finite margin"):
        MetricSpec(name="g", role="guardrail")
    with pytest.raises(ValueError, match="takes no margin"):
        MetricSpec(name="s", role="secondary", margin=0.1)
    bayes = analyze(ARMS, N, [300, 330], method="bayesian", options={"seed": 2})
    c = bayes.comparisons[0]
    old = bayes.model_copy(update={"comparisons": [c.model_copy(update={"ci_relative": None})]})
    with pytest.raises(ValueError, match="decided on its interval"):
        fixed([600, 700], guardrails={"g": old}, metrics=[guard("g", 0.1)])
    with pytest.raises(ValueError, match="spec says secondary"):
        fixed([600, 700], guardrails={"g": fixed([300, 330])},
              metrics=[MetricSpec(name="g", role="secondary")])
    with pytest.raises(ValueError, match="no result"):
        fixed([600, 700], secondary={"s": fixed([300, 330])}, metrics=[guard("g", 0.1)])


def test_guardrail_from_given_effects():
    effects = [effect("B", -0.01, 0.02), effect("C", -0.2, -0.12)]
    r = fixed([600, 700, 620], ["A", "B", "C"], guardrails={"latency": effects},
              metrics=[guard("latency", 0.05, scale="difference")])
    assert r.guardrails[0].outcomes == [GuardrailOutcome.NON_INFERIOR, GuardrailOutcome.REGRESSED]


# --------------------------------------------------------------------- #
#  The plan
# --------------------------------------------------------------------- #

def _plan(**kw):
    base = dict(primary_metric="conv", variants=ARMS, method="fixed", planned_visitors=40000,
                metrics=[guard("refunds", 0.1, direction="lower_is_better"),
                         MetricSpec(name="signups", role="secondary")])
    return AnalysisPlan(**{**base, **kw})


def test_plan_supplies_specs_and_flags_added_metrics():
    plan = _plan()
    r = fixed([600, 700], plan=plan, guardrails={"refunds": fixed([400, 395])},
              secondary={"signups": fixed([300, 330]), "extra": fixed([50, 60])})
    assert r.guardrails[0].direction == MetricDirection.LOWER_IS_BETTER
    assert RiskFlag.METRIC_ADDED_POST_HOC in r.risk_flags
    fields = {d.field: d.flag for d in r.plan_check.deviations}
    assert fields == {"metrics.extra": RiskFlag.METRIC_ADDED_POST_HOC}
    dropped = fixed([600, 700], plan=plan)
    assert {d.field: d.flag for d in dropped.plan_check.deviations} == {
        "metrics.refunds": None, "metrics.signups": None}
    assert not dropped.plan_check.follows_plan and dropped.risk_flags == []


def test_plan_refuses_other_specs_and_corrections():
    plan = _plan(metric_correction="benjamini_hochberg")
    with pytest.raises(ValueError, match="differs from the plan's"):
        fixed([600, 700], plan=plan, guardrails={"refunds": fixed([400, 395])},
              metrics=[guard("refunds", 0.2, direction="lower_is_better")])
    with pytest.raises(ValueError, match="differs from the plan's 'benjamini_hochberg'"):
        fixed([600, 700], plan=plan, secondary={"signups": fixed([300, 330])},
              metric_correction="holm")
    r = fixed([600, 700], plan=plan, secondary={"signups": fixed([300, 330])})
    assert r.analysis_settings.metric_correction == Correction.BENJAMINI_HOCHBERG


def test_plan_validates_metrics_and_keeps_old_hashes():
    with pytest.raises(ValueError, match="unique"):
        _plan(metrics=[MetricSpec(name="s", role="secondary")] * 2)
    with pytest.raises(ValueError, match="is the primary metric"):
        _plan(metrics=[MetricSpec(name="conv", role="secondary")])
    with pytest.raises(ValueError, match="primary_metric, not in metrics"):
        _plan(metrics=[MetricSpec(name="x", role="primary")])
    with pytest.raises(ValueError, match="not a correction across metrics"):
        _plan(metric_correction="sidak")
    bare = _plan(metrics=[])
    assert "metrics" not in bare.canonical() and "metric_correction" not in bare.canonical()


# --------------------------------------------------------------------- #
#  The recommendation
# --------------------------------------------------------------------- #

def test_regressed_guardrail_blocks_ship():
    r = fixed([600, 700], recommend=True, guardrails={"refunds": fixed([400, 600])},
              metrics=[guard("refunds", 0.1, direction="lower_is_better")])
    row = r.recommendation.by_variant[0]
    assert row.action == RecommendedAction.DO_NOT_SHIP and r.recommendation.rule_version == "4"
    kinds = {(e.kind, e.field) for e in row.evidence}
    assert (EvidenceKind.GUARDRAIL_CI_HIGH, "guardrails[0].effects[0].ci[1]") in kinds
    assert "regressed" in r.recommendation.rationale


def test_regressed_guardrail_rolls_back_a_sequential_test():
    x = [600, 700]
    r = analyze(ARMS, N, x, method="sequential", looks=looks(ARMS, x), recommend=True,
                options=SequentialOptions(tau=0.0001),
                guardrails={"refunds": fixed([400, 600])},
                metrics=[guard("refunds", 0.1, direction="lower_is_better")])
    assert r.recommendation.action == RecommendedAction.STOP_AND_ROLLBACK


def test_inconclusive_guardrail_holds_ship_and_non_inferior_allows_it():
    held = fixed([600, 700], recommend=True, guardrails={"ret": fixed([1000, 990])},
                 metrics=[guard("ret", 0.05)])
    rec = held.recommendation
    assert rec.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    assert RiskFlag.GUARDRAIL_INCONCLUSIVE in rec.caveats
    assert "guardrail_inconclusive" not in rec.rationale.split("Diagnostic flags")[-1] \
        or "Diagnostic flags" not in rec.rationale
    shipped = fixed([600, 700], recommend=True, guardrails={"ret": fixed([1000, 990])},
                    metrics=[guard("ret", 0.5)])
    assert shipped.recommendation.action == RecommendedAction.SHIP
    assert "Every guardrail is non-inferior" in shipped.recommendation.rationale


def test_guardrails_do_not_override_a_hold():
    r = fixed([600, 700], recommend=True, look_id="day 3",
              guardrails={"refunds": fixed([400, 600])},
              metrics=[guard("refunds", 0.1, direction="lower_is_better")])
    assert r.recommendation.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    no_ship = fixed([600, 590], recommend=True, guardrails={"ret": fixed([1000, 990])},
                    metrics=[guard("ret", 0.05)])
    assert no_ship.recommendation.action == RecommendedAction.DO_NOT_SHIP


def test_result_with_metrics_round_trips_through_json():
    r = fixed([600, 700], recommend=True, secondary={"s": fixed([300, 330])},
              guardrails={"g": fixed([1000, 990])}, metrics=[guard("g", 0.05)])
    back = from_json("AnalysisResult", to_json(r))
    assert isinstance(back, AnalysisResult) and back == r
