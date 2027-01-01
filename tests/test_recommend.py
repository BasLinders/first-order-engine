"""
recommend() and analyze(recommend=True) (roadmap A2; docs/dev/design/recommendation.md).

Each rule of the note's section 4 on a real or hand-edited result, the precedence and flags of
section 5, the Bayesian level of section 6, and the evidence: every value it carries is the
value of the field it names.
"""

import datetime as dt
import re

import pytest

from foe import analyze
from foe.analysis import (
    AnalysisResult,
    EvidenceKind,
    Recommendation,
    RecommendedAction,
    recommend,
)
from foe.analysis.recommend import bayes_level
from foe.core.models import (
    GroupSequentialStatus,
    RiskFlag,
    SequentialDataPoint,
    SequentialStatus,
)
from foe.schemas import from_json, to_json

A = RecommendedAction
DAY0 = dt.date(2026, 1, 1)


def _looks(variants, visitors, conversions, days=4):
    out = []
    for k in range(days):
        share = (k + 1) / days
        for label, n, x in zip(variants, visitors, conversions):
            out.append(SequentialDataPoint(
                date=DAY0 + dt.timedelta(days=k), variant_name=label,
                visitors=round(n * share), conversions=round(x * share),
            ))
    return out


def _resolve(result: AnalysisResult, path: str):
    """The value at an evidence path such as 'comparisons[1].looks[3].llr'."""
    obj = result
    for name, index in re.findall(r"(\w+)(?:\[(\d+)\])?", path):
        obj = getattr(obj, name)
        if index:
            obj = obj[int(index)]
    return obj


def _check_evidence(result: AnalysisResult, rec: Recommendation) -> None:
    for row in rec.by_variant:
        for ev in row.evidence:
            value = _resolve(result, ev.field)
            if ev.kind == EvidenceKind.STATUS:
                assert ev.value is None and ev.status == getattr(value, "value", value)
            else:
                assert ev.status is None and ev.value == value


def _with_rec(result: AnalysisResult) -> Recommendation:
    rec = recommend(result)
    _check_evidence(result, rec)
    return rec


def _edit(result, i, **fields):
    """result with comparison i's fields replaced (the models are frozen)."""
    comparisons = list(result.comparisons)
    comparisons[i] = comparisons[i].model_copy(update=fields)
    return result.model_copy(update={"comparisons": comparisons})


def _statuses(result, i, statuses, **look_fields):
    """result with comparison i's looks given these statuses (and fields), in order."""
    looks = result.comparisons[i].looks
    assert len(looks) == len(statuses)
    new = [look.model_copy(update={"status": s, **look_fields})
                           for look, s in zip(looks, statuses)]
    return _edit(result, i, looks=new)


# --------------------------------------------------------------------- #
#  Opt-in and round trip
# --------------------------------------------------------------------- #

def test_recommendation_is_none_unless_asked():
    assert analyze(["a", "b"], [1000, 1000], [50, 60]).recommendation is None


def test_analyze_flag_equals_the_function_and_round_trips():
    result = analyze(["a", "b", "c"], [10_000] * 3, [500, 600, 430], recommend=True)
    plain = result.model_copy(update={"recommendation": None})
    assert result.recommendation == recommend(plain)
    back = from_json("AnalysisResult", to_json(result))
    assert back == result
    assert recommend(back.model_copy(
        update={"recommendation": None})) == result.recommendation
    assert Recommendation.model_validate_json(result.recommendation.model_dump_json()) == \
        result.recommendation
    assert result.recommendation.rule_version == "4"


# --------------------------------------------------------------------- #
#  Fixed and exact
# --------------------------------------------------------------------- #

def test_fixed_ship_harm_and_no_difference():
    result = analyze(["a", "b", "c", "d"], [10_000] * 4, [500, 600, 400, 505])
    rec = _with_rec(result)
    rows = {r.variant: r for r in rec.by_variant}
    assert (rows["b"].action, rows["b"].harm_shown) == (A.SHIP, False)
    assert (rows["c"].action, rows["c"].harm_shown) == (A.DO_NOT_SHIP, True)
    assert (rows["d"].action, rows["d"].harm_shown) == (A.DO_NOT_SHIP, False)
    assert rec.action == A.SHIP and rec.variants == ["b"]
    level = result.comparisons[0].analysis_settings.alpha_per_comparison
    p = rows["b"].evidence[0]
    assert p.kind == EvidenceKind.P_VALUE and p.threshold == level
    assert {e.kind for e in rows["b"].evidence} >= {
        EvidenceKind.DIFF_CI_LOW, EvidenceKind.DIFF_CI_HIGH, EvidenceKind.RELATIVE_CI_LOW}
    assert "does not show that it has no effect" in rec.rationale


def test_fixed_no_effect_is_do_not_ship():
    rec = _with_rec(analyze(["a", "b"], [10_000, 10_000], [500, 505]))
    assert rec.action == A.DO_NOT_SHIP and rec.variants == ["b"]
    assert "no benefit was shown" in rec.rationale


def test_fixed_with_look_id_keeps_collecting():
    result = analyze(["a", "b"], [10_000, 10_000], [500, 650], look_id="day-7")
    rec = _with_rec(result)
    assert rec.action == A.CONTINUE_COLLECTING_DATA
    assert [r.action for r in rec.by_variant] == [A.CONTINUE_COLLECTING_DATA]
    assert RiskFlag.FIXED_HORIZON_PEEKING in rec.caveats
    assert "look_id" in rec.rationale


@pytest.mark.parametrize("alternative,harm", [("greater", False), ("less", True)])
def test_one_sided_lower_rate(alternative, harm):
    result = analyze(["a", "b"], [10_000, 10_000], [500, 400],
                     options={"alternative": alternative})
    (row,) = _with_rec(result).by_variant
    assert row.action == A.DO_NOT_SHIP and row.harm_shown is harm


def test_one_sided_less_never_ships_a_higher_rate():
    result = analyze(["a", "b"], [10_000, 10_000], [500, 650],
                     options={"alternative": "less"})
    (row,) = _with_rec(result).by_variant
    assert row.action == A.DO_NOT_SHIP and not row.harm_shown


def test_exact_method():
    result = analyze(["a", "b"], [400, 400], [20, 45], method="exact")
    rec = _with_rec(result)
    assert rec.action == A.SHIP and rec.variants == ["b"]
    assert rec.by_variant[0].evidence[0].threshold == pytest.approx(0.05)


# --------------------------------------------------------------------- #
#  Bayesian
# --------------------------------------------------------------------- #

def test_bayes_level():
    assert bayes_level(1) == pytest.approx(0.95)
    assert bayes_level(3) == pytest.approx(0.95 ** (1 / 3))


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("offset,expected,harm", [
    ("level", A.SHIP, False),
    ("below_level", A.CONTINUE_COLLECTING_DATA, False),
    (0.10, A.DO_NOT_SHIP, False),
    (0.11, A.CONTINUE_COLLECTING_DATA, False),
    ("harm", A.DO_NOT_SHIP, True),
])
def test_bayesian_bands(k, offset, expected, harm):
    result = analyze(["a"] + [f"v{i}" for i in range(k)], [5_000] * (k + 1),
                     [250] * (k + 1), method="bayesian", options={"seed": 3})
    level = bayes_level(k)
    p = {"level": level, "below_level": level - 0.005,
        "harm": (1 - level) / 2}.get(offset, offset)
    result = _edit(result, 0, prob_beat_control=p)
    row = _with_rec(result).by_variant[0]
    assert (row.action, row.harm_shown) == (expected, harm)
    assert row.evidence[0].kind == EvidenceKind.PROBABILITY_BEATS_CONTROL


def test_bayesian_with_three_challengers_needs_the_split_level():
    result = analyze(["a", "b", "c", "d"], [5_000] * 4, [250] * 4, method="bayesian",
                     options={"seed": 3})
    result = _edit(result, 0, prob_beat_control=0.97)  # above 0.95, below 0.983
    rec = _with_rec(result)
    assert rec.by_variant[0].action == A.CONTINUE_COLLECTING_DATA
    assert "split across 3 challengers" in rec.rationale


# --------------------------------------------------------------------- #
#  Sequential and group-sequential
# --------------------------------------------------------------------- #

def _sequential(conversions=(500, 520)):
    variants, visitors = ["a", "b"], [10_000, 10_000]
    return analyze(variants, visitors, list(conversions), method="sequential",
                   looks=_looks(variants, visitors, list(conversions)), options={"tau": 1e-4})


def _gsd(k=1):
    variants = ["a"] + [f"v{i}" for i in range(k)]
    visitors, conversions = [10_000] * (k + 1), [500] * (k + 1)
    return analyze(variants, visitors, conversions, method="group_sequential",
                   looks=_looks(variants, visitors, conversions),
                   options={"max_visitors": 40_000})


def test_msprt_reads_the_first_crossing():
    S = SequentialStatus
    result = _statuses(_sequential(), 0, [S.CONTINUE, S.WINNER, S.CONTINUE, S.CONTINUE])
    rec = _with_rec(result)
    row = rec.by_variant[0]
    assert row.action == A.SHIP and rec.action == A.SHIP
    assert row.evidence[0].field == "comparisons[0].looks[1].status"
    llr = row.evidence[1]
    assert llr.kind == EvidenceKind.LLR and llr.field == "comparisons[0].looks[1].llr"
    assert llr.threshold == result.comparisons[0].looks[1].upper_bound


@pytest.mark.parametrize("last,expected,harm", [
    (SequentialStatus.SIGNIFICANT_LOSS, A.STOP_AND_ROLLBACK, True),
    (SequentialStatus.LOSER, A.DO_NOT_SHIP, False),
    (SequentialStatus.CAP_REACHED, A.DO_NOT_SHIP, False),
    (SequentialStatus.CONTINUE, A.CONTINUE_COLLECTING_DATA, False),
])
def test_msprt_statuses(last, expected, harm):
    S = SequentialStatus
    result = _statuses(_sequential(), 0, [S.CONTINUE] * 3 + [last])
    row = _with_rec(result).by_variant[0]
    assert (row.action, row.harm_shown) == (expected, harm)
    if last == S.LOSER:
        assert row.evidence[1].threshold == result.comparisons[0].looks[3].lower_bound


def test_msprt_real_winner():
    rec = _with_rec(_sequential((500, 700)))
    assert rec.action == A.SHIP


@pytest.mark.parametrize("z,expected,harm", [
    (4.0, A.SHIP, False), (-4.0, A.STOP_AND_ROLLBACK, True),
])
def test_gsd_significant_takes_its_direction_from_z(z, expected, harm):
    G = GroupSequentialStatus
    result = _statuses(_gsd(), 0, [G.CONTINUE, G.SIGNIFICANT, G.SIGNIFICANT, G.SIGNIFICANT],
                       z_score=z)
    row = _with_rec(result).by_variant[0]
    assert (row.action, row.harm_shown) == (expected, harm)
    assert row.evidence[1].field == "comparisons[0].looks[1].z_score"


@pytest.mark.parametrize("last,expected", [
    (GroupSequentialStatus.CAP_REACHED, A.DO_NOT_SHIP),
    (GroupSequentialStatus.CONTINUE, A.CONTINUE_COLLECTING_DATA),
])
def test_gsd_other_statuses(last, expected):
    G = GroupSequentialStatus
    result = _statuses(_gsd(), 0, [G.CONTINUE] * 3 + [last])
    assert _with_rec(result).by_variant[0].action == expected


# --------------------------------------------------------------------- #
#  Combining challengers and flags
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("statuses,expected", [
    (("significant+", "significant-", "continue"), A.SHIP),
    (("significant-", "continue", "cap_reached"), A.STOP_AND_ROLLBACK),
    (("continue", "cap_reached", "cap_reached"), A.CONTINUE_COLLECTING_DATA),
    (("cap_reached", "cap_reached", "cap_reached"), A.DO_NOT_SHIP),
])
def test_precedence(statuses, expected):
    result = _gsd(3)
    for i, s in enumerate(statuses):
        z = -4.0 if s.endswith("-") else 4.0
        result = _statuses(result, i, [s.rstrip("+-")] * 4, z_score=z)
    rec = _with_rec(result)
    assert rec.action == expected
    assert rec.variants == [r.variant for r in rec.by_variant if r.action == expected]


def test_several_winners_listed_by_rate():
    result = analyze(["a", "b", "c", "d"], [10_000] * 4, [500, 640, 700, 505])
    rec = _with_rec(result)
    assert rec.action == A.SHIP and rec.variants == ["c", "b"]
    assert "not compared with each other" in rec.rationale


def test_gating_flag_forces_investigation():
    result = analyze(["a", "b"], [10_000, 12_000], [500, 700])
    assert RiskFlag.SRM_DETECTED in result.risk_flags
    rec = _with_rec(result)
    assert rec.action == A.INVESTIGATE_DATA_QUALITY and rec.variants == []
    assert rec.blocking_flags == [RiskFlag.SRM_DETECTED]
    assert rec.by_variant[0].action == A.SHIP  # kept for the record
    assert RiskFlag.SRM_DETECTED not in rec.caveats


def test_insufficient_variance_keeps_collecting():
    result = analyze(["a", "b"], [1_000, 1_000], [0, 0])
    assert RiskFlag.INSUFFICIENT_VARIANCE in result.risk_flags
    rec = _with_rec(result)
    assert rec.action == A.CONTINUE_COLLECTING_DATA
    assert RiskFlag.INSUFFICIENT_VARIANCE in rec.caveats


def test_rationale_quotes_the_fields():
    result = analyze(["a", "b"], [10_000, 10_000], [500, 600])
    rec = _with_rec(result)
    assert rec.rationale.startswith("Ship b.")
    assert f"p = {result.comparisons[0].p_value:.4f}" in rec.rationale


def test_sequential_p_values_are_evidence():
    """C1.17: the always-valid and repeated p-values, with the interval ends, as evidence."""
    for result, kind in (
        (_sequential((500, 700)), EvidenceKind.ALWAYS_VALID_P_VALUE),
        (analyze(["a", "b"], [10_000] * 2, [500, 700], method="group_sequential",
                 looks=_looks(["a", "b"], [10_000] * 2, [500, 700]),
                 options={"max_visitors": 40_000}), EvidenceKind.REPEATED_P_VALUE),
    ):
        rec = _with_rec(result)
        row = rec.by_variant[0]
        kinds = {e.kind for e in row.evidence}
        assert {kind, EvidenceKind.DIFF_CI_LOW, EvidenceKind.DIFF_CI_HIGH} <= kinds
        p = next(e for e in row.evidence if e.kind == kind)
        assert p.threshold == result.comparisons[0].analysis_settings.alpha_per_comparison
        assert row.action == A.SHIP and p.value <= p.threshold
        assert kind.value.replace("_p_value", "").replace(
            "_", "-") + " p" in rec.rationale


def test_results_without_sequential_p_values_keep_their_evidence():
    result = _sequential((500, 700))
    traj = result.comparisons[0]
    looks = [lk.model_copy(update=dict(always_valid_p_value=None, ci_diff_low=None,
                                       ci_diff_high=None)) for lk in traj.looks]
    old = result.model_copy(update=dict(
        comparisons=[traj.model_copy(update=dict(looks=looks))]))
    row = _with_rec(old).by_variant[0]
    assert {e.kind for e in row.evidence} == {EvidenceKind.STATUS, EvidenceKind.LLR}
