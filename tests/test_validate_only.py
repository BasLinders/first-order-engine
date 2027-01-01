"""
``analyze(validate_only=True)`` (roadmap item A7): accepts and refuses what the analysis does, and
shows nothing of its outcome.
"""

import datetime
import inspect
import typing

import pytest

from foe import analyze
from foe.analysis import AnalysisPlan
from foe.core.models import (
    AnalysisResult,
    AnalysisValidation,
    BayesianOptions,
    MetricSpec,
    RiskFlag,
    SequentialDataPoint,
)
from foe.core.models.validation import VALIDATION_FLAGS
from foe.schemas import from_json, to_json

COUNTS = dict(variants=["A", "B"], visitors=[10000, 10000], conversions=[500, 700])
SUMS = [{"sum": 25000.0, "sum_sq": 2.0e6}, {"sum": 36000.0, "sum_sq": 3.0e6}]
LOOKS = [
    SequentialDataPoint(date=datetime.date(2026, 1, d), variant_name=v, visitors=n,
                        conversions=n * x // 10000)
    for v, x in (("A", 500), ("B", 700)) for d, n in ((1, 5000), (2, 10000))
]
OUTCOMES = {"arms", "comparisons", "sensitivity", "secondary", "guardrails", "rope",
            "complier_effect", "dilution", "recommendation", "conversions", "rate", "p_value"}


def both(**kw):
    kw = {**COUNTS, **kw}
    return analyze(**kw), analyze(**kw, validate_only=True)


@pytest.mark.parametrize("kw", [
    {},
    {"method": "exact", "visitors": [60, 60], "conversions": [5, 12]},
    {"method": "bayesian", "options": BayesianOptions(
        seed=1), "sensitivity": ["fixed"]},
    {"method": "sequential", "options": {"tau": 1e-4}, "looks": LOOKS},
    {"method": "group_sequential", "options": {"max_visitors": 40000}, "looks": LOOKS},
    {"values": SUMS},
    {"rope": {"low": -0.02, "high": 0.02}, "recommend": True, "look_id": "day 3"},
    {"dilution": {"visitors": [20000, 20000], "conversions": [700, 900]}},
    {"exposure": {"exposed": [0, 5000], "exposed_conversions": [0, 400]}},
])
def test_matches_the_analysis(kw):
    result, check = both(**kw)
    assert isinstance(result, AnalysisResult) and isinstance(check, AnalysisValidation)
    assert (check.method, check.metric_kind, check.srm) == (
        result.method, result.metric_kind, result.srm)
    assert check.variants == ["A", "B"] and check.visitors == [
        a.visitors for a in result.arms]
    assert check.analysis_settings == result.analysis_settings
    assert check.risk_flags == [f for f in result.risk_flags if f in VALIDATION_FLAGS]
    assert check.passed


def test_shows_no_outcome():
    _, check = both(sensitivity=["exact"], rope={"low": -0.02, "high": 0.02}, recommend=True,
                    visitors=[60, 60], conversions=[5, 12])
    dumped = check.model_dump()
    assert not OUTCOMES & set(dumped)
    assert from_json("AnalysisValidation", to_json(check)) == check


def test_flags_that_tell_the_outcome_are_withheld():
    small = dict(visitors=[10000, 10000], conversions=[500, 505])
    guard = analyze(["A", "B"], [10000, 10000], [500, 480])
    result, check = both(**small, guardrails={"signup": guard}, metrics=[
        MetricSpec(name="signup", role="guardrail", margin=0.05)])
    assert RiskFlag.GUARDRAIL_INCONCLUSIVE in result.risk_flags and check.risk_flags == []


def test_every_gating_flag_of_analyze_is_shown():
    _, check = both(visitors=[10000, 9000])
    assert check.risk_flags == [RiskFlag.SRM_DETECTED] and not check.passed
    _, check = both(dilution={"visitors": [20000, 24000], "conversions": [700, 900]})
    assert RiskFlag.TRIGGER_IMBALANCE in check.risk_flags and not check.passed


def test_plan():
    plan = AnalysisPlan(primary_metric="cr", variants=["A", "B"], method="fixed",
                        planned_visitors=30000)
    result, check = both(plan=plan, plan_hash=plan.plan_hash(), alpha=0.1)
    assert check.plan_check == result.plan_check and not check.plan_check.follows_plan
    assert check.risk_flags == [RiskFlag.ALPHA_CHANGED, RiskFlag.STOPPED_BEFORE_PLAN]
    assert check.passed


@pytest.mark.parametrize("kw", [
    {"conversions": [500, 10001]},
    {"variants": ["A", "A"]},
    {"method": "sequential", "options": {"tau": 1e-4}},
    # Refused after the primary's test: by its engine, the ROPE and a guardrail.
    {"method": "exact", "options": {"max_visitors_per_arm": 100}},
    {"method": "sequential", "options": {"tau": 1e-4}, "looks": LOOKS,
     "rope": {"low": -0.02, "high": 0.02}},
    {"guardrails": {"signup": analyze(["A", "C"], [100, 100], [5, 5])},
     "metrics": [{"name": "signup", "role": "guardrail", "margin": 0.05}]},
])
def test_refuses_what_the_analysis_refuses(kw):
    messages = []
    for validate_only in (False, True):
        with pytest.raises(ValueError) as error:
            analyze(**{**COUNTS, **kw}, validate_only=validate_only)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


def test_the_overload_lists_every_parameter():
    full = typing.get_overloads(analyze)[1]
    a, b = inspect.signature(full).parameters, inspect.signature(analyze).parameters
    assert list(a) == list(b)
    for name in a:
        assert a[name].default == b[name].default
        assert name == "validate_only" or a[name].annotation == b[name].annotation
