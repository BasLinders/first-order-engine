"""
The serial gate from the primary to the secondary metrics, and the pre-test planner's level across
challengers (roadmap item C2.2; docs/dev/derivations/multiplicity.md, sections 5 and 13).
"""

import datetime as dt

import pytest

from foe import analyze
from foe.analysis.roles import primary_rejects
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisPlan,
    Correction,
    MetricGate,
    MetricSpec,
    SequentialDataPoint,
)
from foe.pretest import PretestEngine
from foe.pretest.core import get_z_alpha, holm_bonferroni_correction
from foe.schemas import from_json, to_json
from foe.stats.distributions import norm
from foe.stats.dunnett import dunnett_critical, dunnett_loadings

V3 = ["A", "B", "C"]
N3 = [20000] * 3
WIN = [600, 760, 780]       # both challengers significant on the primary
SPLIT = [600, 760, 610]     # only B significant
TWO_SIDED = AlternativeHypothesis.TWO_SIDED


def fixed(conversions, variants=V3, **kw):
    return analyze(variants, [20000] * len(variants), conversions, **kw)


def secondaries():
    return {"s1": fixed([300, 380, 390]), "s2": fixed([1000, 1010, 995])}


def flat(r, field):
    return [v for m in r.secondary for v in getattr(m, field)]


# --------------------------------------------------------------------- #
#  The gate
# --------------------------------------------------------------------- #

def test_gate_opens_when_every_challenger_rejects():
    r = fixed(WIN, secondary=secondaries())
    assert primary_rejects(r) == [True, True]
    assert r.analysis_settings.metric_gate == MetricGate.SERIAL
    assert not any(m.gated for m in r.secondary)
    assert flat(r, "significant") == [p <= 0.05 for p in flat(r, "adjusted_p_values")]
    assert any(flat(r, "significant"))  # s1 is found once the gate is open


def test_gate_closes_when_one_challenger_does_not_reject():
    gated = fixed(SPLIT, secondary=secondaries())
    open_ = fixed(SPLIT, secondary=secondaries(), metric_gate="none")
    assert primary_rejects(gated) == [True, False]
    assert all(m.gated for m in gated.secondary)
    assert not any(flat(gated, "significant"))
    # The family is still corrected and reported; only the decisions are withheld.
    assert flat(gated, "adjusted_p_values") == flat(open_, "adjusted_p_values")
    assert any(flat(open_, "significant"))
    assert open_.analysis_settings.metric_gate == MetricGate.NONE
    assert not any(m.gated for m in open_.secondary)


def test_untested_effect_stays_untested_when_gated():
    bayes = analyze(V3, N3, [300, 330, 310], method="bayesian", options={"seed": 3})
    r = fixed(SPLIT, secondary={"b": bayes, "s": fixed([300, 380, 390])})
    assert r.secondary[0].gated and r.secondary[0].significant == [None, None]
    assert r.secondary[1].significant == [False, False]


def test_guardrails_and_rope_status_are_not_gated():
    spec = [MetricSpec(name="g", role="guardrail", margin=0.10),
            MetricSpec(name="s", role="secondary", rope={"low": -0.02, "high": 0.02})]
    kw = dict(secondary={"s": fixed([300, 380, 390])}, guardrails={"g": fixed([900, 905, 898])},
              metrics=spec)
    gated = fixed(SPLIT, **kw)
    open_ = fixed(SPLIT, metric_gate="none", **kw)
    assert gated.secondary[0].gated
    assert gated.guardrails == open_.guardrails
    assert gated.secondary[0].rope_status == open_.secondary[0].rope_status is not None


def test_two_variants():
    arms = ["A", "B"]
    win = analyze(arms, [20000] * 2, [600, 760],
                  secondary={"s": fixed([300, 380], arms)})
    lose = analyze(arms, [20000] * 2, [600, 610],
                   secondary={"s": fixed([300, 380], arms)})
    assert win.secondary[0].significant == [True] and not win.secondary[0].gated
    assert lose.secondary[0].significant == [False] and lose.secondary[0].gated


def test_bayesian_primary_is_ungated():
    r = analyze(V3, N3, SPLIT, method="bayesian", options={
                "seed": 1}, secondary=secondaries())
    assert r.analysis_settings.metric_gate == MetricGate.NONE
    assert not any(m.gated for m in r.secondary)
    with pytest.raises(ValueError, match="Bayesian"):
        analyze(V3, N3, SPLIT, method="bayesian", options={"seed": 1}, secondary=secondaries(),
                metric_gate="serial")


def _looks(variants, conversions, n=20000, k=4):
    return [SequentialDataPoint(date=dt.date(2026, 1, d + 1), variant_name=v,
                                visitors=n * (d + 1) // k, conversions=x * (d + 1) // k)
            for d in range(k) for v, x in zip(variants, conversions)]


@pytest.mark.parametrize("method,options", [
    ("sequential", {"tau": 1e-4}), ("group_sequential", {"max_visitors": 60000}),
])
def test_sequential_primaries_gate_on_their_decisions(method, options):
    for counts, expected in ((WIN, [True, True]), (SPLIT, [True, False])):
        r = analyze(V3, N3, counts, method=method, looks=_looks(V3, counts), options=options,
                    secondary={"s": fixed([300, 380, 390])})
        assert primary_rejects(r) == expected
        assert r.secondary[0].gated == (not all(expected))


def test_exact_primary():
    arms = ["A", "B", "C"]
    r = analyze(arms, [300] * 3, [10, 40, 12], method="exact",
                secondary={"s": analyze(arms, [300] * 3, [30, 60, 62])})
    assert primary_rejects(r) == [c.is_significant for c in r.comparisons]


def test_gate_refusals_and_plan():
    with pytest.raises(ValueError, match="metric_gate applies"):
        fixed(WIN, metric_gate="serial")
    with pytest.raises(ValueError):
        fixed(WIN, secondary=secondaries(), metric_gate="sometimes")
    plan = AnalysisPlan(primary_metric="conversion", variants=V3, method="fixed",
                        planned_visitors=60000,
                        metrics=[MetricSpec(name="s1", role="secondary"),
                                 MetricSpec(name="s2", role="secondary")],
                        metric_gate="none")
    r = fixed(SPLIT, secondary=secondaries(), plan=plan)
    assert r.analysis_settings.metric_gate == MetricGate.NONE
    with pytest.raises(ValueError, match="differs from the plan"):
        fixed(SPLIT, secondary=secondaries(), plan=plan, metric_gate="serial")


def test_plan_without_a_gate_keeps_its_hash():
    plan = AnalysisPlan(primary_metric="conversion", variants=V3, method="fixed",
                        planned_visitors=60000)
    assert "metric_gate" not in plan.canonical()


def test_round_trip():
    r = fixed(SPLIT, secondary=secondaries())
    back = from_json("AnalysisResult", to_json(r))
    assert back == r and back.secondary[0].gated


# --------------------------------------------------------------------- #
#  The pre-test planner
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("variants", [3, 4, 6])
@pytest.mark.parametrize("alternative", list(AlternativeHypothesis))
def test_planner_uses_dunnetts_critical_value(variants, alternative):
    two = alternative == TWO_SIDED
    expected = dunnett_critical(dunnett_loadings(1, [1] * (variants - 1)), 0.05, two)
    assert get_z_alpha(variants, 0.05, alternative) == pytest.approx(
        expected, rel=1e-12)
    assert get_z_alpha(variants, 0.05, alternative) < holm_bonferroni_correction(
        variants, 0.05, alternative)
    assert get_z_alpha(variants, 0.05, alternative, correction=Correction.BONFERRONI) == \
        holm_bonferroni_correction(variants, 0.05, alternative)


def test_planner_two_variants_and_allocation():
    assert get_z_alpha(2, 0.05, TWO_SIDED) == pytest.approx(norm.ppf(0.975))
    unequal = get_z_alpha(4, 0.05, TWO_SIDED, allocation=[0.5, 0.5, 0.5])
    assert unequal == pytest.approx(
        dunnett_critical(dunnett_loadings(1, [0.5] * 3), 0.05))
    assert get_z_alpha(4, 0.05, TWO_SIDED, allocation=[0.5]) == unequal
    with pytest.raises(ValueError, match="dunnett or bonferroni"):
        get_z_alpha(4, 0.05, TWO_SIDED, correction=Correction.SIDAK)


def test_binomial_size_plans_at_dunnett_continuous_at_bonferroni():
    p1, mde = 0.05, 0.10
    p2 = p1 * (1 + mde)
    z = get_z_alpha(4, 0.05, TWO_SIDED)
    var = p1 * (1 - p1) + p2 * (1 - p2)
    n = PretestEngine.calculate_fixed_sample_size(
        p1, mde, num_variants=4)["n_per_variant"]
    assert n == pytest.approx((z + norm.ppf(0.8)) ** 2 * var / (p2 - p1) ** 2, abs=1)
    mean, variance = 25.0, 900.0
    zb = holm_bonferroni_correction(4, 0.05, TWO_SIDED)
    nc = PretestEngine.calculate_fixed_sample_size_continuous(mean, variance, 0.05, 4)
    assert nc["n_per_variant"] == pytest.approx(
        (zb + norm.ppf(0.8)) ** 2 * 2 * variance / (mean * 0.05) ** 2, abs=1)
