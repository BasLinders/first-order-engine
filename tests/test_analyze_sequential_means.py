"""
A mean per visitor as the primary of ``analyze()`` with the sequential methods (roadmap item A12;
docs/dev/design/continuous-primary.md, sections 2, 3, 5, 7 and 8): looks with sums.
"""

import datetime
import math
import re

import numpy as np
import pandas as pd
import pytest

from foe import analyze
from foe.analysis import AnalysisPlan, AnalysisResult, recommend
from foe.core.models import (
    GroupSequentialMeanTrajectory,
    GroupSequentialOptions,
    RiskFlag,
    SequentialDataPoint,
    SequentialMeanTrajectory,
    SequentialOptions,
)
from foe.schemas import from_json, to_json
from foe.sequential import GSDEngine, SequentialEngine

DAYS = [datetime.date(2026, 1, d) for d in range(1, 9)]
TAU = 0.25  # an MDE of 0.50 per visitor
SEQ = {"method": "sequential", "options": {"tau": TAU}}
GSD = {"method": "group_sequential", "options": {"max_visitors": 32000}}
BOTH = pytest.mark.parametrize("method", [SEQ, GSD], ids=[
                               "sequential", "group_sequential"])


def looks(lifts=(1.0, 1.0), seed=5, daily=2000, days=8, refunds=False, buy=0.05):
    """Cumulative sums per day; every visitor arrives and buys on one day."""
    rng = np.random.default_rng(seed)
    out = []
    for label, lift in zip("ABCD", lifts):
        y = np.where(rng.random(daily * days) < buy, lift * \
                     rng.lognormal(3.5, 0.8, daily * days), 0)
        if refunds:
            y[::500] = -10.0
        for day in range(days):
            seen = y[:daily * (day + 1)]
            out.append(SequentialDataPoint(
                date=DAYS[day], variant_name=label, visitors=seen.size,
                conversions=int((seen > 0).sum()), sum=seen.sum(), sum_sq=(seen ** 2).sum(),
                negative_units=int((seen < 0).sum())))
    return out


def call(points, **kw):
    last = {p.variant_name: p for p in points}  # points are in date order
    given = dict(
        variants=list(last), visitors=[p.visitors for p in last.values()],
        conversions=[p.conversions for p in last.values()], looks=points,
        values=[{"sum": p.sum, "sum_sq": p.sum_sq, "negative_units": p.negative_units}
                for p in last.values()])
    return analyze(**{**given, **kw})


def frame(points):
    return pd.DataFrame([{
        "measurement_date": p.date, "variant_name": p.variant_name, "units": p.visitors,
        "sum": p.sum, "sum_sq": p.sum_sq} for p in points])


# --------------------------------------------------------------------- #
#  The engines' results, unchanged
# --------------------------------------------------------------------- #

def test_sequential_is_the_engine():
    points = looks((1, 1.3, 0.8))
    r = call(points, method="sequential", alpha=0.1, look_id="x",
             options=SequentialOptions(tau=TAU, type_ii_error=0.1, max_visitors=15000))
    assert r.comparisons == SequentialEngine().process_mean_trajectory(
        frame(points), mde=0.5, alpha=0.1, beta=0.1, max_units=15000, control_group_name="A",
        look_id="x")
    assert r.metric_kind == "mean" and r.arms[1].mean == r.comparisons[0].final.estimate
    assert r.analysis_settings.input_hash == r.comparisons[0].analysis_settings.input_hash
    assert r.analysis_settings.tau == TAU


@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_group_sequential_is_the_engine(alternative):
    points = looks((1, 1.3, 0.8))
    r = call(points, method="group_sequential", alpha=0.1, options=GroupSequentialOptions(
        max_visitors=30000, spending_function="pocock", alternative=alternative))
    assert r.comparisons == GSDEngine().process_mean_trajectory(
        frame(points), alpha=0.1, max_units=30000, spending_method="pocock",
        control_group_name="A", alternative=alternative)


@BOTH
def test_comparisons_are_in_arm_order(method):
    points = looks((1, 1.3, 0.8))
    r = call(points, **method)
    shuffled = call(points, looks=points[::-1], **method)
    assert [c.variant_name for c in shuffled.comparisons] == ["B", "C"]
    assert [c.looks for c in shuffled.comparisons] == [c.looks for c in r.comparisons]


@BOTH
def test_json_round_trip_and_arrays(method):
    r = call(looks((1, 1.4)), recommend=True, rope={
        "low": -0.05, "high": 0.05, "scale": "difference"}, **method)
    again = from_json("AnalysisResult", to_json(r))
    assert again == r and type(again.comparisons[0]) is type(r.comparisons[0])
    assert isinstance(
        r.comparisons[0], (SequentialMeanTrajectory, GroupSequentialMeanTrajectory))
    assert recommend(again) == r.recommendation
    assert r.to_arrays()["observed_diff"][0] == r.comparisons[0].final.observed_diff


@BOTH
def test_result_type_follows_the_kind(method):
    points = looks()
    r = call(points, **method)
    with pytest.raises(ValueError, match="returns (Group)?SequentialTrajectory"):
        AnalysisResult(**{**dict(r), "metric_kind": None})
    plain = [p.model_copy(update={"sum": None, "sum_sq": None}) for p in points]
    rates = call(plain, values=None, **method)
    with pytest.raises(ValueError, match="returns (Group)?SequentialMeanTrajectory"):
        AnalysisResult(**{**dict(rates), "metric_kind": "mean"})
    with pytest.raises(ValueError, match="no test of a mean"):
        AnalysisResult(**{**dict(r), "method": "exact"})


# --------------------------------------------------------------------- #
#  Recommendation, gate, ROPE, other metrics
# --------------------------------------------------------------------- #

@BOTH
def test_actions(method):
    r = call(looks((1, 1.6)), recommend=True, **method)
    assert (r.recommendation.action, r.recommendation.variants) == ("ship", ["B"])
    assert "with a higher mean per visitor" in r.recommendation.rationale
    r = call(looks((1, 0.5)), recommend=True, **method)
    assert r.recommendation.action == "stop_and_rollback"
    assert "with a lower mean per visitor" in r.recommendation.rationale
    r = call(looks((1, 1), days=3), recommend=True, **method)
    assert r.recommendation.action == "continue_collecting_data"
    assert " rate" not in r.recommendation.rationale


def test_the_horizon_ends_the_test():
    points = looks((1, 1.02))
    for method in (GSD, {"method": "sequential", "options": {"tau": TAU, "max_visitors": 16000}}):
        r = call(points, recommend=True, **method)
        assert r.comparisons[0].final.status == "cap_reached"
        assert r.recommendation.action == "do_not_ship"


@BOTH
def test_the_mean_decides_and_orders_not_the_share_of_buyers(method):
    """B has fewer buyers than the control and C, who spend more."""
    points = looks((1.0, 1.0), seed=1, buy=0.08)
    few = [p.model_copy(update={"variant_name": label}) for label, lift in (("B", 4), ("C", 2.6))
           for p in looks((1.0, lift), seed=2, buy=0.05) if p.variant_name == "B"]
    many = [p for p in points if p.variant_name == "A"]
    r = call(many + few[8:] + few[:8], recommend=True, **method)
    assert [a.label for a in r.arms] == ["A", "C", "B"]
    assert r.arms[2].rate < r.arms[0].rate and r.arms[2].mean > r.arms[1].mean > r.arms[0].mean
    assert (r.recommendation.action, r.recommendation.variants) == ("ship", ["B", "C"])
    assert "by estimated mean" in r.recommendation.rationale


@BOTH
def test_evidence_paths_resolve(method):
    r = call(looks((1, 1.6)), recommend=True, **method)
    evidence = r.recommendation.by_variant[0].evidence
    assert len(evidence) > 2
    for e in evidence:
        value = r
        for name, i in re.findall(r"(\w+)(?:\[(\d+)\])?", e.field):
            value = getattr(value, name)
            value = value[int(i)] if i else value
        assert value == (e.status if e.value is None else e.value)


@BOTH
def test_rope(method):
    r = call(looks((1, 1.6)), rope={"low": -0.05,
             "high": 0.05, "scale": "difference"}, **method)
    final, (effect,) = r.comparisons[0].final, r.rope.effects
    assert effect.ci == (final.ci_diff_low, final.ci_diff_high)
    assert effect.estimate == final.observed_diff and r.rope.statuses == ["above_rope"]


def test_relative_rope():
    limits = {"low": -0.02, "high": 0.02}
    r = call(looks((1, 1.6)), rope=limits, **GSD)
    final = r.comparisons[0].final
    assert r.rope.effects[0].ci == (final.ci_relative_low, final.ci_relative_high)
    with pytest.raises(ValueError, match="use scale='difference'"):
        call(looks((1, 1.6)), rope=limits, **SEQ)


def test_no_relative_effect_without_a_positive_control_mean():
    points = [SequentialDataPoint(date=DAYS[0], variant_name=v, visitors=1000, conversions=x,
                                  negative_units=100, sum=s, sum_sq=9000.0)
              for v, x, s in (("A", 10, -500.0), ("B", 90, 200.0))]
    r = call(points, rope={"low": -0.02, "high": 0.02}, **GSD)
    assert r.rope.effects[0].ci is None and r.rope.statuses == ["inconclusive"]
    with pytest.raises(ValueError, match="revenue"):
        analyze(["A", "B"], [1000, 1000], [50, 60], guardrails={"revenue": r},
                metrics=[{"name": "revenue", "role": "guardrail", "margin": 0.05}])


@BOTH
def test_secondaries_and_the_gate(method):
    rate = analyze(["A", "B"], [16000, 16000], [800, 1000])
    opened = call(looks((1, 1.6)), secondary={"conversion": rate}, **method)
    closed = call(looks((1, 1.0)), secondary={"conversion": rate}, **method)
    assert not opened.secondary[0].gated and closed.secondary[0].gated


@BOTH
def test_guardrail_blocks_a_ship(method):
    worse = analyze(["A", "B"], [16000, 16000], [800, 500])
    spec = {"name": "signup", "role": "guardrail", "margin": 0.05}
    r = call(looks((1, 1.6)), guardrails={"signup": worse}, metrics=[spec], recommend=True,
             **method)
    assert r.recommendation.action != "ship"


@BOTH
def test_no_variance(method):
    points = [SequentialDataPoint(date=d, variant_name=v, visitors=n, conversions=0, sum=0,
                                  sum_sq=0)
              for v in "AB" for d, n in zip(DAYS, (0, 1000))]
    r = call(points, recommend=True, **method)
    assert RiskFlag.INSUFFICIENT_VARIANCE in r.risk_flags
    assert r.recommendation.action == "continue_collecting_data"


@BOTH
def test_a_change_of_currency(method):
    points = looks((1, 1.2))
    k = 0.85
    options = dict(method["options"])
    if "tau" in options:
        options["tau"] *= k * k
    other = [p.model_copy(
        update={"sum": k * p.sum, "sum_sq": k * k * p.sum_sq}) for p in points]
    a = call(points, **method).to_arrays()
    b = call(other, method=method["method"], options=options).to_arrays()
    for name in ("llr", "always_valid_p_value", "z_score", "ci_relative_low"):
        if name in a:
            np.testing.assert_allclose(b[name], a[name], rtol=1e-9)
    np.testing.assert_allclose(b["ci_diff_low"], k * a["ci_diff_low"], rtol=1e-9)


# --------------------------------------------------------------------- #
#  Plan
# --------------------------------------------------------------------- #

def plan(method, **kw):
    return AnalysisPlan(**{**dict(primary_metric="revenue", metric_kind="mean",
                                  variants=["A", "B"], **method), **kw})


@BOTH
def test_plan_followed(method):
    """No route is planned and no sums of logs are needed: these methods have one test."""
    p = plan(method, mde=0.5)
    r = call(looks(), plan=p, plan_hash=p.plan_hash())
    assert r.plan_check.follows_plan and r.method == method["method"]


def test_plan_checks_tau_against_the_mde():
    with pytest.raises(ValueError, match="must equal mde"):
        plan(SEQ, mde=0.3)


def test_plan_of_the_other_kind():
    points = looks()
    with pytest.raises(ValueError, match="conversion rate .* but values"):
        call(points, plan=plan(SEQ, metric_kind=None))
    with pytest.raises(ValueError, match="mean per visitor, but no values"):
        call(points, values=None, plan=plan(SEQ))


# --------------------------------------------------------------------- #
#  Input
# --------------------------------------------------------------------- #

@BOTH
def test_looks_and_values_go_together(method):
    points = looks()
    with pytest.raises(ValueError, match="give the arms' values as well"):
        call(points, values=None, **method)
    partly = points[:-3] + [points[-3].model_copy(update={"sum": None, "sum_sq": None})]
    with pytest.raises(ValueError, match="every look needs sum and sum_sq"):
        call(points, looks=partly + points[-2:], **method)
    with pytest.raises(ValueError, match="takes no looks"):
        call(points, method="fixed")


def test_the_latest_look_equals_the_values():
    points = looks(refunds=True)
    last = [p for p in points if p.date == DAYS[-1]]
    good = [{"sum": p.sum, "sum_sq": p.sum_sq, "negative_units": p.negative_units}
        for p in last]
    near = {**good[1], "sum": good[1]["sum"] * (1 + 1e-13)}
    assert call(points, values=[good[0], near], **SEQ).metric_kind == "mean"
    for name, value in (("sum", 1.001), ("sum_sq", 1.001), ("negative_units", 2)):
        wrong = {**good[1], name: good[1][name] * value}
        with pytest.raises(ValueError, match=f"latest look of 'B' .* has {name} "):
            call(points, values=[good[0], wrong], **SEQ)


def test_a_sum_of_zero_after_refunds_leaves_room_for_rounding():
    a, b = (SequentialDataPoint(date=DAYS[0], variant_name=v, visitors=100, conversions=5,
                                negative_units=5, sum=s, sum_sq=500.0)
            for v, s in (("A", 0.0), ("B", 1e-14)))
    values = [{"sum": 0.0, "sum_sq": 500.0, "negative_units": 5}] * 2
    assert call([a, b], values=values, **SEQ).arms[1].total == 0.0


@pytest.mark.parametrize("sums, match", [
    ({"sum": 5.0}, "both sum and sum_sq"),
    ({"sum": 100.0, "sum_sq": 10.0}, "too small"),
    ({"sum": -5.0, "sum_sq": 100.0}, "sign of sum"),
    ({"sum": 0.0, "sum_sq": 0.0}, "sum_sq 0"),
    ({"sum": math.inf, "sum_sq": 1.0}, "finite"),
    ({"negative_units": 2}, "needs sum"),
    ({"sum": 5.0, "sum_sq": 100.0, "negative_units": 999}, "exceed units"),
])
def test_impossible_looks_refused(sums, match):
    with pytest.raises(ValueError, match=match):
        SequentialDataPoint(date=DAYS[0], variant_name="A",
                            visitors=1000, conversions=10, **sums)
