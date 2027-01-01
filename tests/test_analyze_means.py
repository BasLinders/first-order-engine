"""
A mean per visitor as the primary of ``analyze()`` (roadmap item A12;
docs/dev/design/continuous-primary.md, sections 2, 3, 5, 7 and 8).
"""

import re

import numpy as np
import pandas as pd
import pytest

from foe import analyze
from foe.analysis import AnalysisPlan, AnalysisResult, recommend
from foe.bayesian import BayesianEngine
from foe.continuous import ContinuousMetricEngine
from foe.continuous.arm_stats import SUM_COLUMNS
from foe.core.models import (
    AnalysisSettings,
    ArmValues,
    BayesianOptions,
    FixedOptions,
    MeanSums,
    MeanTestResult,
    RiskFlag,
)
from foe.core.models.means import interval_side
from foe.schemas import from_json, to_json

VALUES = tuple(ArmValues.model_fields)


def arms(seed=4, n=(20000, 20000), lifts=(1.0, 1.3), spend="lognormal"):
    rng = np.random.default_rng(seed)
    out = []
    for label, size, lift in zip("ABCD", n, lifts):
        draw = rng.lognormal(
            3.5, 1, size) if spend == "lognormal" else rng.gamma(2, 25, size)
        out.append(MeanSums.from_values(label, np.where(
            rng.random(size) < 0.05, draw * lift, 0)))
    return out


def call(sums, logs=True, **kw):
    values = [{f: getattr(s, f) for f in VALUES if logs or not f.startswith("sum_log")}
              for s in sums]
    return analyze([s.label for s in sums], [s.units for s in sums],
                   [s.positive_units for s in sums], values=values, **kw)


def plan(**kw):
    return AnalysisPlan(**{**dict(
        primary_metric="revenue", metric_kind="mean", variants=["A", "B"], method="fixed",
        planned_visitors=40000), **kw})


# --------------------------------------------------------------------- #
#  The engines' results, unchanged
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("options", [
    {}, {"alternative": "greater"}, {"route": "normal"}, {"route": "lognormal"}])
def test_fixed_is_the_engine(options):
    sums = arms(n=(20000,) * 3, lifts=(1, 1.3, 0.8))
    r = call(sums, options=options, alpha=0.1, look_id="x")
    assert r.comparisons == ContinuousMetricEngine.mean_test_from_sums(
        sums, alpha=0.1, look_id="x", **options)
    assert r.metric_kind == "mean" and RiskFlag.SRM_DETECTED not in r.risk_flags
    assert r.analysis_settings.input_hash == r.comparisons[0].analysis_settings.input_hash
    for arm, s in zip(r.arms, sums):
        assert (arm.visitors, arm.conversions, arm.total) == (
            s.units, s.positive_units, s.sum)
        assert arm.mean == s.sum / s.units and arm.rate == s.positive_units / s.units


@pytest.mark.parametrize("logs", [True, False])
def test_bayesian_is_the_engine(logs):
    sums = arms(n=(20000,) * 3, lifts=(1, 1.3, 0.8))
    r = call(sums, logs, method="bayesian",
             options=BayesianOptions(seed=3, n_samples=20000))
    frame = pd.DataFrame([{"variant_name": s.label, **{
        c: getattr(s, c) if logs or not c.startswith("sum_log") else np.nan for c in SUM_COLUMNS
    }} for s in sums])
    expected = BayesianEngine().run_mean_analysis_from_sums(
        frame, "A", route=None if logs else "normal", seed=3, n_samples=20000)
    assert [c.route for c in r.comparisons] == ["lognormal" if logs else "normal"] * 2
    assert [c.prob_beat_control for c in r.comparisons] == [
        c.prob_beat_control for c in expected]


def test_srm_is_on_visitors():
    r = call(arms(n=(20000, 18000)), recommend=True)
    assert RiskFlag.SRM_DETECTED in r.risk_flags
    assert r.recommendation.action == "investigate_data_quality"


def test_json_round_trip_and_arrays():
    r = call(arms(), sensitivity=[BayesianOptions(seed=1)], recommend=True, rope={
        "low": -0.02, "high": 0.02})
    again = from_json("AnalysisResult", to_json(r))
    assert again == r and isinstance(again.comparisons[0], MeanTestResult)
    assert recommend(again) == r.recommendation
    arrays = r.to_arrays()
    assert arrays["absolute_diff"][0] == r.comparisons[0].absolute_diff
    assert arrays["ci_relative_upper"][0] == r.comparisons[0].ci_relative[1]


def test_result_type_follows_the_kind():
    r = call(arms())
    with pytest.raises(ValueError, match="returns FrequentistResult"):
        AnalysisResult(**{**dict(r), "metric_kind": None})
    rates = analyze(["A", "B"], [1000, 1000], [50, 60])
    assert (rates.metric_kind, rates.arms[0].mean,
            rates.arms[0].total) == (None, None, None)
    with pytest.raises(ValueError, match="returns MeanTestResult"):
        AnalysisResult(**{**dict(rates), "metric_kind": "mean"})


# --------------------------------------------------------------------- #
#  Recommendation, sensitivity, ROPE, other metrics
# --------------------------------------------------------------------- #

def test_the_mean_decides_not_the_share_of_buyers():
    """Fewer buyers who spend much more: a lower rate, a higher mean."""
    rng = np.random.default_rng(2)
    a = np.where(rng.random(20000) < 0.06, rng.gamma(2, 25, 20000), 0)
    b = np.where(rng.random(20000) < 0.05, rng.gamma(2, 45, 20000), 0)
    sums = [MeanSums.from_values("A", a), MeanSums.from_values("B", b)]
    for method in ("fixed", "bayesian"):
        r = call(sums, method=method, recommend=True)
        assert r.arms[1].rate < r.arms[0].rate and r.arms[1].mean > r.arms[0].mean
        assert (r.recommendation.action, r.recommendation.variants) == ("ship", ["B"])
    r = call(sums[::-1], sensitivity=[BayesianOptions(seed=1)], recommend=True)
    assert r.recommendation.action == "do_not_ship" and r.recommendation.by_variant[0].harm_shown
    assert "its mean per visitor is lower" in r.recommendation.rationale
    (check,) = r.sensitivity
    assert check.agrees and check.verdicts[0].verdict == "harm"
    r = call(sums[::-1], method="bayesian", sensitivity=["fixed"])
    assert r.sensitivity[0].agrees and r.sensitivity[0].verdicts[0].verdict == "harm"


def test_ship_order_is_by_the_estimated_mean():
    r = call(arms(seed=1, n=(40000,) * 3, lifts=(1, 1.3, 1.6)), recommend=True)
    assert r.recommendation.variants == ["C", "B"]
    assert "by estimated mean" in r.recommendation.rationale


def test_evidence_paths_resolve():
    r = call(arms(), recommend=True)
    assert r.recommendation.by_variant[0].evidence
    for e in r.recommendation.by_variant[0].evidence:
        value = r
        for name, i, j in re.findall(r"(\w+)(?:\[(\d+)\])?(?:\[(\d+)\])?", e.field):
            value = getattr(value, name)
            value = value[int(i)] if i else value
        assert value == e.value


def test_direction_does_not_flip_on_an_interval_end_next_to_zero():
    assert interval_side((-1e-9, 0.4)) > 0 > interval_side((-0.4, 1e-9))
    assert interval_side((0.1, np.inf)) > 0 > interval_side((-np.inf, -0.1))
    assert interval_side((-np.inf, np.inf)) == 0


@pytest.mark.parametrize("scale", ["relative", "difference"])
def test_rope(scale):
    limits = {"low": -0.01, "high": 0.01, "scale": scale}
    r = call(arms(n=(40000, 40000), lifts=(1, 1.4)), rope=limits)
    c, (effect,) = r.comparisons[0], r.rope.effects
    assert effect.ci == (c.ci_relative if scale == "relative" else c.ci_diff)
    assert effect.estimate == (c.uplift if scale == "relative" else c.absolute_diff)
    assert effect.alpha_side == 0.025 and r.rope.statuses == ["above_rope"]


def test_secondaries_and_the_gate():
    rate = analyze(["A", "B"], [20000, 20000], [1000, 1300])
    opened = call(arms(lifts=(1, 1.5)), secondary={"conversion": rate})
    closed = call(arms(lifts=(1, 1.0)), secondary={"conversion": rate})
    assert opened.comparisons[0].is_significant and not opened.secondary[0].gated
    assert not closed.comparisons[0].is_significant and closed.secondary[0].gated


def test_a_mean_as_secondary_and_guardrail():
    revenue = call(arms(lifts=(1, 1.02)))
    spec = {"name": "revenue", "role": "guardrail", "margin": 0.5}
    for source in (revenue, revenue.comparisons):
        r = analyze(["A", "B"], [20000, 20000], [1000, 1300], guardrails={"revenue": source},
                    metrics=[spec], recommend=True)
        assert r.guardrails[0].outcomes == ["non_inferior"]
        assert r.guardrails[0].effects[0].ci == revenue.comparisons[0].ci_relative
        assert r.recommendation.action == "ship"
        s = analyze(["A", "B"], [20000, 20000], [1000, 1300],
                    secondary={"revenue": source})
        assert s.secondary[0].adjusted_p_values == [revenue.comparisons[0].p_value]


def test_no_variance():
    r = analyze(["A", "B"], [1000, 1000], [0, 0], values=[{"sum": 0, "sum_sq": 0}] * 2,
                recommend=True, rope={"low": -0.02, "high": 0.02})
    assert r.risk_flags == [RiskFlag.INSUFFICIENT_VARIANCE]
    assert r.recommendation.action == "continue_collecting_data"
    assert r.rope.statuses == ["inconclusive"]


# --------------------------------------------------------------------- #
#  Plan
# --------------------------------------------------------------------- #

def test_plan_followed():
    p = plan(sensitivity=["bayesian"], mde=0.1)
    r = call(arms(), plan=p, plan_hash=p.plan_hash())
    assert r.plan_check.follows_plan and r.sensitivity[0].method == "bayesian"
    assert p.plan_hash() != plan(metric_kind=None, sensitivity=[
                       "bayesian"], mde=0.1).plan_hash()


def test_plan_and_route():
    r = call(arms(), plan=plan(), options=FixedOptions(route="normal"))
    (d,) = r.plan_check.deviations
    assert (d.field, d.planned, d.used, d.flag) == (
        "options.route", None, "normal", "options_changed")
    assert call(arms(), plan=plan(
        options={"route": "normal"}), logs=False).plan_check.follows_plan


def test_plan_needs_the_log_sums_when_it_leaves_the_route_open():
    assert call(arms(), logs=False).comparisons[0].route_reason == "no_log_sums"
    for p in (plan(), plan(options={"route": "normal"}, sensitivity=["bayesian"])):
        with pytest.raises(ValueError, match="leaves the test to the lognormality check"):
            call(arms(), logs=False, plan=p)


def test_plan_of_the_other_kind():
    with pytest.raises(ValueError, match="mean per visitor, but no values"):
        analyze(["A", "B"], [20000, 20000], [1000, 1100], plan=plan())
    with pytest.raises(ValueError, match="conversion rate .* but values"):
        call(arms(), plan=plan(metric_kind=None))


@pytest.mark.parametrize("change, match", [
    ({"method": "exact"}, "'exact' does not take a mean"),
    ({"sensitivity": ["exact"]}, "'exact' does not take a mean"),
    ({"options": {"reduction_factor": 0.8}}, "reduction_factor"),
    ({"method": "bayesian", "options": {"history": {
        "conversions": 5, "visitors": 100, "weight": 1.0}}}, "history"),
    ({"metric_kind": "ratio"}, "cannot be the primary"),
    ({"metric_kind": None, "options": {"route": "normal"}}, "route is for a mean"),
    ({"exposure": True}, "conversion primary"),
])
def test_plans_refused(change, match):
    with pytest.raises(ValueError, match=match):
        plan(**change)


def test_old_plans_keep_their_hash():
    # Recorded with FOE 3.9.0.
    p = AnalysisPlan(primary_metric="cr", variants=["A", "B"], method="fixed",
                     planned_visitors=1000, sensitivity=["bayesian"], mde=0.01)
    assert p.plan_hash() == "b4c33c270247640399dace0ced7ce3a804aba10e0638e8c13f73770c3b69f104"


# --------------------------------------------------------------------- #
#  Input
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("kw, match", [
    ({"method": "exact"}, "'exact' does not take a mean"),
    ({"method": "group_sequential", "options": {"max_visitors": 50000}}, "needs looks"),
    ({"sensitivity": ["exact"]}, "'exact' does not take a mean"),
    ({"options": {"reduction_factor": 0.8}}, "reduction_factor"),
    ({"exposure": {"exposed": [0, 5],
     "exposed_conversions": [0, 1]}}, "conversion primary"),
    ({"dilution": {"visitors": [30000] * 2,
     "conversions": [1500] * 2}}, "conversion primary"),
])
def test_calls_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        call(arms(), **kw)


def test_values_refused():
    a = {"sum": 100.0, "sum_sq": 1000.0}
    ok = dict(variants=["A", "B"], visitors=[1000, 1000], conversions=[50, 50])
    analyze(**ok, values=[a, a])
    analyze(**ok, values=[ArmValues(**a)] * 2)
    for values, match in [
        ([a], "1 entries for 2"),
        (a, "one ArmValues"),
        ([a, {"sum": 100.0}], "sum_sq"),
        ([a, {**a, "sum_logs": 3.0}], "sum_logs"),
        ([a, {**a, "sum_sq": 100.0}], "'B': sum_sq .* too small"),
        ([a, {**a, "sum_log": 1, "sum_log_sq": 1, "sum_log_cube": 1, "sum_log_fourth": 1}],
         "every variant, or for none"),
    ]:
        with pytest.raises(ValueError, match=match):
            analyze(**ok, values=values)
    with pytest.raises(ValueError, match="needs the sums of logs"):
        analyze(**ok, values=[a, a], options={"route": "lognormal"})
    with pytest.raises(ValueError, match="route is for a mean"):
        analyze(**ok, options={"route": "normal"})
    with pytest.raises(ValueError, match="route is for a mean"):
        analyze(**ok, sensitivity=[BayesianOptions(route="normal")])


def test_settings_echo_the_route():
    s = call(arms()).analysis_settings
    assert isinstance(s, AnalysisSettings)
    assert (s.route, s.metric_kind, s.correction, s.srm_alpha) == (
        "lognormal", "mean", "none", 0.01)
