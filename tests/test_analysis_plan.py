"""
The analysis plan and analyze(plan=...) (roadmap C1.2; docs/dev/design/analysis-plan.md).

The hash is stable and canonical; the plan validates on its own; each deviation is listed with
its flag, and a call that follows the plan has none; a call without a plan is unchanged; the
recommendation keeps collecting data when a fixed or exact test stops before the plan, and when
a fixed or exact plan stops early and runs another method (C1.19,
docs/dev/design/plan-method-switch.md).
"""

import datetime as dt

import pytest
from pydantic import ValidationError

from foe import analyze
from foe.analysis import (
    AnalysisPlan,
    BayesianOptions,
    ExactOptions,
    FixedOptions,
    GroupSequentialOptions,
    PlanCheck,
    RecommendedAction,
    SequentialOptions,
    plan_hash,
    recommend,
)
from foe.core.models import AlternativeHypothesis, RiskFlag, SequentialDataPoint
from foe.schemas import from_json, to_json

F = RiskFlag
VARIANTS = ["a", "b"]
VISITORS = [10_000, 10_000]
CONVERSIONS = [300, 360]  # fixed: p about 0.016, ship
BASE = dict(primary_metric="conversion", variants=VARIANTS, method="fixed",
            planned_visitors=20_000)


def _plan(**fields):
    return AnalysisPlan(**{**BASE, **fields})


def _run(plan, **kwargs):
    args = dict(variants=VARIANTS, visitors=VISITORS, conversions=CONVERSIONS)
    args.update(kwargs)
    return analyze(args.pop("variants"), args.pop("visitors"), args.pop("conversions"),
                   plan=plan, **args)


def _fields(result):
    return [(d.field, d.flag) for d in result.plan_check.deviations]


# --------------------------------------------------------------------- #
#  The hash
# --------------------------------------------------------------------- #

def test_reference_hash():
    """The canonical form of BASE is pinned: an accidental change to it changes every hash."""
    assert _plan().canonical() == {
        "primary_metric": "conversion",
        "variants": ["a", "b"],
        "method": "fixed",
        "alpha": 0.05,
        "options": {"alternative": "two-sided", "reduction_factor": 1.0},
        "planned_visitors": 20_000,
    }
    assert _plan().plan_hash() == (
        "705cf0450a3f76858d45d1908d22ef0597d052f9d6306cd4b59ec3dbd4c0a0ee"
    )


def test_hash_is_64_hex_and_survives_json():
    plan = _plan(sensitivity=["bayesian"], notes="checkout test", expected_split=[1, 1])
    h = plan.plan_hash()
    assert len(h) == 64 and all(c in "0123456789abcdef" for c in h)
    back = AnalysisPlan.model_validate_json(plan.model_dump_json())
    assert back == plan and back.plan_hash() == h
    assert plan_hash(plan.model_dump(mode="json")) == h


def test_defaults_filled_in_give_the_same_hash():
    assert _plan().plan_hash() == _plan(options=FixedOptions(), alpha=0.05).plan_hash()
    assert _plan(sensitivity=["bayesian"]).plan_hash() == \
        _plan(sensitivity=[BayesianOptions()]).plan_hash()


def test_seed_is_left_out():
    a = _plan(method="bayesian", options=BayesianOptions(seed=1))
    b = _plan(method="bayesian", options=BayesianOptions(seed=2))
    assert a.plan_hash() == b.plan_hash()


@pytest.mark.parametrize("change", [
    dict(primary_metric="revenue"),
    dict(variants=["a", "c"]),
    dict(expected_split=[1, 2]),
    dict(alpha=0.1),
    dict(options=FixedOptions(alternative="greater")),
    dict(sensitivity=["exact"]),
    dict(planned_visitors=30_000),
    dict(mde=0.005),
    dict(power=0.8),
    dict(experiment_id="exp-1"),
    dict(notes="x"),
    dict(method="exact"),
])
def test_every_other_field_changes_the_hash(change):
    assert _plan(**change).plan_hash() != _plan().plan_hash()


# --------------------------------------------------------------------- #
#  Plan validation
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("fields,match", [
    (dict(options=ExactOptions()), "takes FixedOptions"),
    (dict(method="bayesian", alpha=0.05), "no significance level"),
    (dict(alpha=1.5), "between 0 and 1"),
    (dict(planned_visitors=None), "needs planned_visitors"),
    (dict(method="sequential", options=SequentialOptions(tau=1e-4)), "takes no planned_visitors"),
    (dict(expected_split=[1, 1, 1]), "3 weights for 2 variants"),
    (dict(expected_split=[1, 0]), "positive"),
    (dict(sensitivity=["fixed"]), "is the primary"),
    (dict(sensitivity=["sequential"]), "cannot be a sensitivity check"),
    (dict(sensitivity=["exact", "exact"]), "twice"),
    (dict(variants=["a", "a"]), "unique"),
    (dict(method="group_sequential", planned_visitors=None), "needs options"),
])
def test_invalid_plans_raise(fields, match):
    with pytest.raises(ValidationError, match=match):
        _plan(**fields)


def test_sequential_mde_must_match_tau():
    fields = dict(method="sequential", planned_visitors=None)
    _plan(**fields, options=SequentialOptions(tau=0.01 ** 2), mde=0.01)
    with pytest.raises(ValidationError, match="must equal mde"):
        _plan(**fields, options=SequentialOptions(tau=1e-4), mde=0.02)
    with pytest.raises(ValidationError, match="takes no sensitivity"):
        _plan(**fields, options=SequentialOptions(tau=1e-4), sensitivity=["fixed"])


# --------------------------------------------------------------------- #
#  Following the plan
# --------------------------------------------------------------------- #

def test_following_the_plan_has_no_deviation():
    plan = _plan(sensitivity=["bayesian"])
    result = _run(plan, plan_hash=plan.plan_hash())
    check = result.plan_check
    assert isinstance(check, PlanCheck)
    assert check.follows_plan and check.deviations == []
    assert check.plan == plan and check.plan_hash == plan.plan_hash()
    assert result.analysis_settings.plan_hash == plan.plan_hash()
    assert result.analysis_settings.sensitivity_methods == ["bayesian"]
    assert result.risk_flags == []


def test_the_plan_supplies_the_choices():
    plan = _plan(method="exact", alpha=0.1, options=ExactOptions(alternative="greater"),
                 expected_split=[2, 1], planned_visitors=600)
    result = _run(plan, visitors=[400, 200], conversions=[20, 25])
    assert result.method.value == "exact"
    s = result.analysis_settings
    assert s.alpha == pytest.approx(
        0.1) and s.alternative == AlternativeHypothesis.GREATER
    assert s.expected_ratio == [2.0, 1.0]
    assert result.plan_check.follows_plan


def test_explicit_arguments_equal_to_the_plan_are_not_deviations():
    plan = _plan()
    result = _run(plan, method="fixed", alpha=0.05, options=FixedOptions(),
                  expected_split=[3, 3], sensitivity=[], metric="conversion")
    assert result.plan_check.follows_plan


def test_dict_plan_is_accepted():
    assert _run(dict(BASE)).plan_check.plan == _plan()


# --------------------------------------------------------------------- #
#  Each deviation and its flag
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("kwargs,expected", [
    (dict(metric="revenue"), [("metric", F.METRIC_ADDED_POST_HOC)]),
    (dict(method="bayesian", options=BayesianOptions(
        seed=1)), [("method", F.METHOD_CHANGED)]),
    (dict(alpha=0.1), [("alpha", F.ALPHA_CHANGED)]),
    (dict(options=FixedOptions(alternative="greater")),
     [("options.alternative", F.OPTIONS_CHANGED)]),
    (dict(expected_split=[2, 1]), [("expected_split", F.ARMS_CHANGED)]),
    (dict(visitors=[5_000, 5_000], conversions=[150, 180]),
     [("planned_visitors", F.STOPPED_BEFORE_PLAN)]),
    (dict(visitors=[15_000, 15_000], conversions=[
     450, 540]), [("planned_visitors", None)]),
    (dict(sensitivity=["bayesian"]), [("sensitivity", None)]),
])
def test_each_deviation(kwargs, expected):
    result = _run(_plan(), **kwargs)
    assert _fields(result) == expected
    assert not result.plan_check.follows_plan
    flags = [flag for _, flag in expected if flag is not None]
    assert all(f in result.risk_flags for f in flags)
    assert all(not f.is_gating for f in flags)


def test_variants_changed():
    plan = _plan(variants=["a", "b", "c"], planned_visitors=20_000)
    result = _run(plan)
    assert _fields(result) == [("variants", F.ARMS_CHANGED)]
    d = result.plan_check.deviations[0]
    assert d.planned == ["a", "b", "c"] and d.used == ["a", "b"]


def test_other_variants_need_their_own_split():
    plan = _plan(variants=["a", "b", "c"], expected_split=[2, 1, 1])
    with pytest.raises(ValueError, match="give expected_split"):
        _run(plan)
    result = _run(plan, expected_split=[2, 1])
    assert _fields(result) == [("variants", F.ARMS_CHANGED),
                   ("expected_split", F.ARMS_CHANGED)]


def test_method_changed_uses_the_new_methods_defaults():
    plan = _plan(alpha=0.1, options=FixedOptions(alternative="greater"), sensitivity=["exact"],
                 planned_visitors=400)
    result = _run(plan, method="bayesian", options=BayesianOptions(seed=1),
                  visitors=[200, 200], conversions=[10, 14])
    # The planned exact check still applies to a Bayesian primary: no sensitivity deviation.
    assert _fields(result) == [("method", F.METHOD_CHANGED)]
    assert result.analysis_settings.alpha is None
    assert result.sensitivity[0].method.value == "exact"


def test_method_changed_drops_checks_the_new_method_cannot_take():
    plan = _plan(sensitivity=["bayesian"])
    result = _run(plan, method="bayesian", options=BayesianOptions(seed=1))
    assert result.sensitivity == []
    assert ("sensitivity", None) in _fields(result)


def test_bayesian_seed_is_not_a_deviation():
    plan = _plan(method="bayesian", options=BayesianOptions(seed=1))
    assert _run(plan, options=BayesianOptions(seed=7)).plan_check.follows_plan


def test_bayesian_option_change():
    plan = _plan(method="bayesian", options=BayesianOptions(seed=1))
    result = _run(plan, options=BayesianOptions(seed=1, n_samples=10_000))
    assert _fields(result) == [("options.n_samples", F.OPTIONS_CHANGED)]


def _looks(days=4):
    out = []
    for k in range(days):
        share = (k + 1) / days
        for label, n, x in zip(VARIANTS, VISITORS, CONVERSIONS):
            out.append(SequentialDataPoint(
                date=dt.date(2026, 1, 1) + dt.timedelta(days=k), variant_name=label,
                visitors=round(n * share), conversions=round(x * share),
            ))
    return out


def test_sequential_plan_has_no_stopped_before_plan():
    plan = _plan(method="group_sequential", planned_visitors=None,
                 options=GroupSequentialOptions(max_visitors=80_000))
    result = _run(plan, looks=_looks())
    assert result.plan_check.follows_plan
    changed = _run(plan, looks=_looks(),
                   options=GroupSequentialOptions(max_visitors=40_000))
    assert _fields(changed) == [("options.max_visitors", F.OPTIONS_CHANGED)]


def test_several_deviations_at_once():
    result = _run(_plan(), alpha=0.1, metric="revenue",
                  visitors=[5_000, 5_000], conversions=[150, 180])
    assert result.risk_flags == [F.METRIC_ADDED_POST_HOC, F.ALPHA_CHANGED,
                                 F.STOPPED_BEFORE_PLAN]


# --------------------------------------------------------------------- #
#  Refused calls
# --------------------------------------------------------------------- #

def test_plan_hash_mismatch_raises():
    plan = _plan()
    with pytest.raises(ValueError, match="has changed since it was recorded"):
        _run(plan, plan_hash=_plan(alpha=0.1).plan_hash())


@pytest.mark.parametrize("kwargs", [dict(plan_hash="0" * 64), dict(metric="conversion")])
def test_plan_arguments_need_a_plan(kwargs):
    with pytest.raises(ValueError, match="give plan"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, **kwargs)


def test_plan_of_wrong_type_raises():
    with pytest.raises(ValueError, match="AnalysisPlan or a dict"):
        _run("fixed")


# --------------------------------------------------------------------- #
#  Without a plan, and the result contract
# --------------------------------------------------------------------- #

def test_without_a_plan_nothing_changes():
    result = analyze(VARIANTS, VISITORS, CONVERSIONS)
    assert result.method.value == "fixed"
    assert result.plan_check is None and result.analysis_settings.plan_hash is None
    with_plan = _run(_plan())
    assert with_plan.comparisons == result.comparisons
    assert with_plan.risk_flags == result.risk_flags


def test_result_round_trips():
    result = _run(
        _plan(sensitivity=[BayesianOptions(seed=1)]), alpha=0.1, recommend=True)
    back = from_json("AnalysisResult", to_json(result))
    assert back == result
    assert back.plan_check.deviations[0].planned == 0.05


# --------------------------------------------------------------------- #
#  The recommendation
# --------------------------------------------------------------------- #

EARLY = dict(visitors=[5_000, 5_000], conversions=[140, 200])  # significant on its own


@pytest.mark.parametrize("method", ["fixed", "exact"])
def test_stopped_before_plan_keeps_collecting_data(method):
    early = dict(visitors=[300, 300], conversions=[10, 25])
    plan = _plan(method=method, planned_visitors=1_000)
    result = _run(plan, recommend=True, **early)
    rec = result.recommendation
    assert rec.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    assert "600 of the planned 1,000 visitors" in rec.rationale
    assert F.STOPPED_BEFORE_PLAN in rec.caveats
    assert "do not change the action: stopped_before_plan" not in rec.rationale
    assert rec.rule_version == "4"
    unplanned = analyze(VARIANTS, early["visitors"], early["conversions"], method=method,
                        recommend=True)
    assert unplanned.recommendation.action == RecommendedAction.SHIP


def test_bayesian_keeps_its_action_when_stopped_before_plan():
    plan = _plan(method="bayesian", options=BayesianOptions(seed=1))
    result = _run(plan, recommend=True, **EARLY)
    rec = result.recommendation
    assert rec.action == RecommendedAction.SHIP
    assert F.STOPPED_BEFORE_PLAN in rec.caveats
    assert "stopped_before_plan" in rec.rationale


def test_other_plan_flags_do_not_change_the_action():
    rec = _run(_plan(), alpha=0.1, recommend=True).recommendation
    assert rec.action == RecommendedAction.SHIP
    assert rec.caveats == [F.ALPHA_CHANGED]


# --------------------------------------------------------------------- #
#  A method switched after stopping early (C1.19)
# --------------------------------------------------------------------- #

# 10,000 visitors an arm: every method crosses at the end
UP, DOWN = [300, 420], [420, 300]
SWITCHES = {
    "bayesian": dict(options=BayesianOptions(seed=1)),
    "sequential": dict(options=SequentialOptions(tau=1e-3)),
    "group_sequential": dict(options=GroupSequentialOptions(max_visitors=80_000)),
}


def _looks_of(conversions, days=4):
    out = []
    for k in range(days):
        share = (k + 1) / days
        for label, n, x in zip(VARIANTS, VISITORS, conversions):
            out.append(SequentialDataPoint(
                date=dt.date(2026, 1, 1) + dt.timedelta(days=k), variant_name=label,
                visitors=round(n * share), conversions=round(x * share),
            ))
    return out


def _used(used, conversions):
    kwargs = dict(SWITCHES.get(used, {}), method=used, recommend=True)
    if used in ("sequential", "group_sequential"):
        kwargs["looks"] = _looks_of(conversions)
    return kwargs


def _switch(planned, used, conversions=UP, planned_visitors=40_000):
    """A plan for ``planned`` run with ``used`` on 10,000 visitors an arm."""
    fields = dict(method=planned, planned_visitors=planned_visitors)
    if planned == "bayesian":
        fields["options"] = BayesianOptions(seed=1)
    return _run(_plan(**fields), conversions=conversions, **_used(used, conversions))


def _unplanned(used, conversions=UP):
    return analyze(VARIANTS, VISITORS, conversions, **_used(used, conversions)).recommendation


@pytest.mark.parametrize("planned", ["fixed", "exact"])
@pytest.mark.parametrize("used", ["bayesian", "sequential", "group_sequential"])
def test_fixed_plan_switched_at_an_early_stop_keeps_collecting_data(planned, used):
    result = _switch(planned, used)
    assert result.risk_flags == [F.METHOD_CHANGED, F.STOPPED_BEFORE_PLAN]
    assert ("planned_visitors", F.STOPPED_BEFORE_PLAN) in _fields(result)
    rec = result.recommendation
    assert rec.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    assert rec.rule_version == "4"
    assert f"the plan's {planned} test is valid only at its planned sample" in rec.rationale
    assert f"a {used} analysis chosen after the data" in rec.rationale
    assert "20,000 of the planned 40,000 visitors" in rec.rationale
    assert "do not change the action: method_changed." in rec.rationale
    unplanned = _unplanned(used)
    assert unplanned.action == RecommendedAction.SHIP
    assert rec.by_variant[0].evidence == unplanned.by_variant[0].evidence


@pytest.mark.parametrize("used", ["sequential", "group_sequential"])
def test_the_hold_covers_a_harmful_challenger(used):
    rec = _switch("fixed", used, conversions=DOWN).recommendation
    assert rec.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    assert not rec.by_variant[0].harm_shown
    assert "for the record: crossed the boundary with a lower rate" in rec.rationale
    assert _unplanned(used, DOWN).action == RecommendedAction.STOP_AND_ROLLBACK


def test_bayesian_plan_run_as_fixed_names_both_methods():
    rec = _switch("bayesian", "fixed").recommendation
    assert rec.action == RecommendedAction.CONTINUE_COLLECTING_DATA
    assert "the fixed test used is not valid" in rec.rationale
    assert "the plan's method is bayesian" in rec.rationale


@pytest.mark.parametrize("used", ["sequential", "group_sequential"])
@pytest.mark.parametrize("conversions, action", [
    (UP, RecommendedAction.SHIP), (DOWN, RecommendedAction.STOP_AND_ROLLBACK),
])
def test_bayesian_plan_switched_early_keeps_the_used_action(used, conversions, action):
    result = _switch("bayesian", used, conversions=conversions)
    assert result.risk_flags == [F.METHOD_CHANGED, F.STOPPED_BEFORE_PLAN]
    rec = result.recommendation
    assert rec.action == action
    assert "do not change the action: method_changed, stopped_before_plan." in rec.rationale


@pytest.mark.parametrize("used", ["bayesian", "sequential", "group_sequential"])
def test_switch_at_the_planned_sample_is_only_a_caveat(used):
    result = _switch("fixed", used, planned_visitors=20_000)
    assert result.risk_flags == [F.METHOD_CHANGED]
    assert result.recommendation.action == RecommendedAction.SHIP


@pytest.mark.parametrize("used", ["bayesian", "sequential"])
def test_switched_recommendation_survives_json(used):
    result = _switch("fixed", used)
    back = from_json("AnalysisResult", to_json(result))
    assert recommend(back.model_copy(
        update={"recommendation": None})) == result.recommendation
