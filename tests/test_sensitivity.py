"""
Sensitivity checks of analyze() and methods_disagree (roadmap C1.1;
docs/dev/design/primary-analysis.md).

The primary is never changed by its checks; verdicts are judged at the primary's one-tail level;
refused combinations raise.
"""

import re

import pytest

from foe import analyze
from foe.analysis import (
    AnalysisResult,
    BayesianOptions,
    ExactOptions,
    FixedOptions,
    RecommendedAction,
    SensitivityCheck,
    VerdictKind,
)
from foe.analysis.recommend import bayes_level
from foe.analysis.sensitivity import tail_level, verdict
from foe.core.models import AnalysisMethod, RiskFlag
from foe.schemas import from_json, to_json

V = VerdictKind
SEED = BayesianOptions(seed=1)
# Fixed shows a benefit (p 0.038 < 0.05); Bayesian P(beat control) 0.968 < 0.975: disagree.
DISAGREE = dict(variants=["a", "b"], visitors=[1_000, 1_000], conversions=[5, 14])


def _resolve(result, path):
    obj = result
    for name, index in re.findall(r"(\w+)(?:\[(\d+)\])?", path):
        obj = getattr(obj, name)
        if index:
            obj = obj[int(index)]
    return obj


def _edit(result, i, **fields):
    comparisons = list(result.comparisons)
    comparisons[i] = comparisons[i].model_copy(update=fields)
    return result.model_copy(update={"comparisons": comparisons})


# --------------------------------------------------------------------- #
#  The primary is unchanged
# --------------------------------------------------------------------- #

def test_no_checks_by_default():
    result = analyze(["a", "b"], [1000, 1000], [50, 60])
    assert result.sensitivity == []
    assert result.analysis_settings.sensitivity_methods is None


@pytest.mark.parametrize("method,checks", [
    ("fixed", ["bayesian"]),
    ("bayesian", ["fixed"]),
])
def test_primary_is_unchanged(method, checks):
    options = SEED if method == "bayesian" else None
    plain = analyze(**DISAGREE, method=method, options=options, recommend=True)
    checked = analyze(**DISAGREE, method=method, options=options, recommend=True,
                      sensitivity=[c if c != "bayesian" else SEED for c in checks])
    assert checked.comparisons == plain.comparisons
    assert checked.srm == plain.srm
    assert checked.arms == plain.arms
    assert [f for f in checked.risk_flags if f !=
        RiskFlag.METHODS_DISAGREE] == plain.risk_flags
    assert checked.analysis_settings.model_copy(update={"sensitivity_methods": None}) == \
        plain.analysis_settings
    assert checked.analysis_settings.sensitivity_methods == [
        AnalysisMethod(c) for c in checks]
    rec, base = checked.recommendation, plain.recommendation
    assert (rec.action, rec.variants, rec.by_variant) == (base.action, base.variants,
                                                          base.by_variant)


def test_disagreement_is_flagged_and_only_a_caveat():
    result = analyze(**DISAGREE, sensitivity=[SEED], recommend=True)
    (check,) = result.sensitivity
    (v,) = check.verdicts
    assert (v.primary_verdict, v.verdict, v.agrees, check.agrees) == \
        (V.BENEFIT, V.NONE, False, False)
    assert RiskFlag.METHODS_DISAGREE in result.risk_flags
    assert result.recommendation.action == RecommendedAction.SHIP
    assert RiskFlag.METHODS_DISAGREE in result.recommendation.caveats


def test_agreement_adds_no_flag():
    result = analyze(["a", "b"], [10_000, 10_000], [500, 650], sensitivity=[SEED])
    assert result.sensitivity[0].agrees
    assert RiskFlag.METHODS_DISAGREE not in result.risk_flags


def test_several_checks_in_order_with_their_own_settings():
    result = analyze(["a", "b"], [300, 300], [10, 22], method="bayesian", options=SEED,
                     sensitivity=["fixed", ExactOptions(sampling_points=16)])
    assert [c.method for c in result.sensitivity] == [
        AnalysisMethod.FIXED, AnalysisMethod.EXACT]
    assert result.sensitivity[0].analysis_settings.alpha == pytest.approx(0.05)
    assert result.analysis_settings.sensitivity_methods == [AnalysisMethod.FIXED,
                                                            AnalysisMethod.EXACT]


def test_check_flags_stay_on_the_check():
    # Sparse counts: the fixed check flags sparse_conversions; the Bayesian primary does not.
    result = analyze(["a", "b"], [40, 40], [2, 3], method="bayesian", options=SEED,
                     sensitivity=["fixed"])
    assert RiskFlag.SPARSE_CONVERSIONS in result.sensitivity[0].comparisons[0].risk_flags
    assert RiskFlag.SPARSE_CONVERSIONS not in result.risk_flags


def test_srm_gate_still_applies():
    result = analyze(["a", "b"], [10_000, 12_000], [500, 700], sensitivity=[SEED],
                     recommend=True)
    assert RiskFlag.SRM_DETECTED in result.risk_flags
    assert result.sensitivity  # the checks still run
    assert result.recommendation.action == RecommendedAction.INVESTIGATE_DATA_QUALITY


def test_round_trip_and_evidence_paths():
    result = analyze(["a", "b", "c"], [5_000] * 3, [250, 300, 240],
                     sensitivity=[SEED], recommend=True)
    assert from_json("AnalysisResult", to_json(result)) == result
    assert AnalysisResult.model_validate_json(result.model_dump_json()) == result
    for check in result.sensitivity:
        for v in check.verdicts:
            assert _resolve(result, v.evidence.field) == v.evidence.value


# --------------------------------------------------------------------- #
#  Levels and verdicts
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("variants,method,options,expected", [
    (2, "fixed", None, 0.025),
    # Dunnett's two-sided critical value for two equal challengers is 2.2121 (multiplicity.md,
    # section 7.1); each tail is Phi(-c).
    (3, "fixed", None, 0.013479),
    (2, "fixed", FixedOptions(alternative="greater"), 0.05),
    (2, "bayesian", SEED, 0.05),
    (4, "bayesian", SEED, 1 - bayes_level(3)),
])
def test_tail_level(variants, method, options, expected):
    labels = [f"v{i}" for i in range(variants)]
    result = analyze(labels, [500] * variants, [25] * \
                     variants, method=method, options=options)
    assert tail_level(result) == pytest.approx(expected, rel=1e-4)


def test_tail_level_of_exact():
    result = analyze(["a", "b"], [100, 100], [5, 9], method="exact")
    assert tail_level(result) == pytest.approx(0.025)


def test_sequential_primary_has_no_level():
    import datetime as dt
    looks = [{"date": dt.date(2026, 1, 1), "variant_name": v, "visitors": 1000,
              "conversions": 50} for v in ("a", "b")]
    result = analyze(["a", "b"], [1000, 1000], [50, 50], method="sequential", looks=looks,
                     options={"tau": 1e-4})
    with pytest.raises(ValueError, match="no sensitivity checks"):
        tail_level(result)


@pytest.mark.parametrize("p,diff,alternative,expected", [
    (0.049, 0.01, "two-sided", V.BENEFIT),
    (0.049, -0.01, "two-sided", V.HARM),
    (0.05, 0.01, "two-sided", V.NONE),  # strict, as is_significant
    (0.024, 0.01, "greater", V.BENEFIT),
    (0.024, -0.01, "greater", V.NONE),
    (0.026, 0.01, "greater", V.NONE),
    (0.024, -0.01, "less", V.HARM),
    (0.024, 0.01, "less", V.NONE),
])
def test_frequentist_verdict(p, diff, alternative, expected):
    result = analyze(["a", "b"], [1000, 1000], [50, 60],
                     options={"alternative": alternative})
    c = result.comparisons[0].model_copy(update={"p_value": p})
    kind, evidence = verdict(c, diff, 0.025, "comparisons[0]")
    assert kind == expected
    assert evidence.threshold == pytest.approx(
        0.05 if alternative == "two-sided" else 0.025)


@pytest.mark.parametrize("p,expected", [
    (0.975, V.BENEFIT), (0.974, V.NONE), (0.026, V.NONE), (0.025, V.HARM),
])
def test_bayesian_verdict(p, expected):
    result = analyze(["a", "b"], [1000, 1000], [50, 60],
                     method="bayesian", options=SEED)
    c = result.comparisons[0].model_copy(update={"prob_beat_control": p})
    kind, evidence = verdict(c, 0.01, 0.025, "comparisons[0]")
    assert kind == expected and evidence.threshold == pytest.approx(0.975)


def test_insufficient_variance_is_untestable_and_not_compared():
    result = analyze(["a", "b"], [1000, 1000], [0, 0], sensitivity=[SEED])
    (v,) = result.sensitivity[0].verdicts
    assert v.primary_verdict == V.UNTESTABLE and v.agrees
    assert RiskFlag.METHODS_DISAGREE not in result.risk_flags


# --------------------------------------------------------------------- #
#  Refused combinations
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("method,sensitivity,match", [
    ("fixed", ["fixed"], "primary"),
    ("fixed", ["bayesian", "bayesian"], "twice"),
    ("fixed", ["sequential"], "cannot be a sensitivity check"),
    ("fixed", "bayesian", "list"),
    ("fixed", [{"seed": 1}], "names or options models"),
])
def test_refused(method, sensitivity, match):
    with pytest.raises(ValueError, match=match):
        analyze(["a", "b"], [1000, 1000], [50, 60],
                method=method, sensitivity=sensitivity)


def test_sequential_primary_refuses_checks():
    import datetime as dt
    looks = [{"date": dt.date(2026, 1, 1), "variant_name": v, "visitors": 1000,
              "conversions": 50} for v in ("a", "b")]
    with pytest.raises(ValueError, match="takes no sensitivity checks"):
        analyze(["a", "b"], [1000, 1000], [50, 50], method="group_sequential", looks=looks,
                options={"max_visitors": 4000}, sensitivity=["fixed"])


def test_exact_check_keeps_its_cap():
    with pytest.raises(ValueError):
        analyze(["a", "b"], [2_000, 2_000], [100, 120], sensitivity=["exact"])


def test_check_model_validates_its_comparisons():
    result = analyze(["a", "b"], [1000, 1000], [50, 60], sensitivity=[SEED])
    check = result.sensitivity[0]
    with pytest.raises(ValueError):
        SensitivityCheck(method="fixed", comparisons=check.comparisons, verdicts=check.verdicts,
                         agrees=True, analysis_settings=check.analysis_settings)
