"""Triggered analysis and dilution: analyze(dilution=...) (roadmap item C2.5)."""

import math

import pytest
from scipy.stats import chi2_contingency

from foe import analyze
from foe.core.models import AnalysisPlan, Dilution, RecommendedAction, RiskFlag
from foe.schemas import from_json, to_json
from foe.stats.distributions import norm

V2 = ["A", "B"]


def test_hand_computed_case():
    # 10,000 assigned an arm, 2,000 triggered in each; triggered conversions 200 and 240; the
    # untriggered convert alike (400 each), so the site-wide effect is the all-up difference.
    r = analyze(V2, [2000, 2000], [200, 240],
                dilution=Dilution(visitors=[10000, 10000], conversions=[600, 640]))
    e = r.dilution.effects[0]
    assert e.trigger_rate == pytest.approx(0.2)
    assert e.triggered_effect == pytest.approx(0.02)
    assert e.estimate == pytest.approx(0.004) == pytest.approx(0.064 - 0.060)
    assert e.estimate_relative == pytest.approx(0.004 / 0.06)
    assert e.complement_effect == pytest.approx(
        0.0) and e.complement_p_value == pytest.approx(1)
    v_tr = 0.1 * 0.9 / 2000 + 0.12 * 0.88 / 2000
    var = 0.2 ** 2 * v_tr + 0.02 ** 2 * 0.2 * 0.8 / 20000
    assert e.se == pytest.approx(math.sqrt(var))
    z = norm.ppf(1 - e.alpha_side)
    assert e.ci == pytest.approx((0.004 - z * e.se, 0.004 + z * e.se))
    assert r.dilution.trigger_rates == [0.2, 0.2]


def test_relative_interval_is_fieller():
    r = analyze(V2, [2000, 2000], [200, 240],
                dilution={"visitors": [10000, 10000], "conversions": [600, 640]})
    e = r.dilution.effects[0]
    z = norm.ppf(1 - e.alpha_side)
    y0 = 0.06
    va, vb = e.se ** 2, y0 * (1 - y0) / 10000
    cov = -0.2 * 0.1 * 0.9 / 10000
    for q in e.ci_relative:
        stat = (e.estimate - q * y0) ** 2 / (va - 2 * q * cov + q * q * vb)
        assert stat == pytest.approx(z * z, rel=1e-9)


def test_imbalance_matches_the_chi_square_test_of_independence():
    triggered, assigned = [2000, 2150, 2040], [10000, 10000, 10100]
    r = analyze(["A", "B", "C"], triggered, [200, 230, 205],
                dilution={"visitors": assigned, "conversions": [600, 650, 610]})
    table = [[t, n - t] for t, n in zip(triggered, assigned)]
    stat, p, _, _ = chi2_contingency(table, correction=False)
    assert r.dilution.imbalance_statistic == pytest.approx(stat, rel=1e-12)
    assert r.dilution.imbalance_p_value == pytest.approx(p, rel=1e-9)


def test_imbalance_gates_the_result():
    r = analyze(V2, [2000, 2300], [200, 260], recommend=True,
                dilution={"visitors": [10000, 10000], "conversions": [600, 660]})
    assert r.dilution.imbalance_p_value < 0.01
    assert RiskFlag.TRIGGER_IMBALANCE in r.risk_flags and RiskFlag.TRIGGER_IMBALANCE.is_gating
    assert r.recommendation.action == RecommendedAction.INVESTIGATE_DATA_QUALITY


def test_complement_effect_is_flagged():
    r = analyze(V2, [2000, 2000], [200, 240],
                dilution={"visitors": [10000, 10000], "conversions": [600, 760]})
    e = r.dilution.effects[0]
    assert e.complement_effect == pytest.approx(120 / 8000)
    assert e.complement_p_value < 0.01
    assert RiskFlag.TRIGGER_COMPLEMENT_EFFECT in r.risk_flags


def test_srm_runs_on_the_assigned_users():
    # Triggered counts that differ a lot are not a sample-ratio mismatch when the assigned
    # counts follow the split; the imbalance check sees them instead.
    ok = analyze(V2, [2000, 2600], [200, 260],
                 dilution={"visitors": [10000, 10000], "conversions": [600, 660]})
    assert ok.srm.p_value == pytest.approx(1.0)
    assert RiskFlag.SRM_DETECTED not in ok.risk_flags
    assert RiskFlag.TRIGGER_IMBALANCE in ok.risk_flags
    bad = analyze(V2, [2000, 2000], [200, 240],
                  dilution={"visitors": [10000, 11000], "conversions": [600, 700]})
    assert RiskFlag.SRM_DETECTED in bad.risk_flags


def test_the_triggered_comparison_is_the_primary():
    plain = analyze(V2, [2000, 2000], [200, 240])
    r = analyze(V2, [2000, 2000], [200, 240],
                dilution={"visitors": [10000, 10000], "conversions": [600, 640]})
    assert r.comparisons == plain.comparisons
    assert [a.visitors for a in r.arms] == [2000, 2000]


def test_everyone_triggered():
    r = analyze(V2, [5000, 5000], [250, 300],
                dilution={"visitors": [5000, 5000], "conversions": [250, 300]})
    e = r.dilution.effects[0]
    assert e.trigger_rate == 1.0 and e.estimate == pytest.approx(e.triggered_effect)
    assert e.complement_effect is None and e.complement_p_value is None
    assert r.dilution.imbalance_statistic == 0.0


def test_one_sided():
    kw = dict(dilution={"visitors": [10000, 10000], "conversions": [600, 640]})
    up = analyze(V2, [2000, 2000], [200, 240], options={"alternative": "greater"}, **kw)
    e = up.dilution.effects[0]
    assert e.ci[1] == math.inf and e.ci_relative[1] == math.inf
    assert e.alpha_side == pytest.approx(0.05)


def test_several_challengers_use_the_per_comparison_level():
    r = analyze(["A", "B", "C"], [2000, 2000, 2000], [200, 240, 210],
                dilution={"visitors": [10000] * 3, "conversions": [600, 640, 610]})
    level = r.analysis_settings.alpha_per_comparison
    assert [e.variant for e in r.dilution.effects] == ["B", "C"]
    assert all(e.alpha_side == pytest.approx(level / 2) for e in r.dilution.effects)


def test_exact_primary():
    r = analyze(V2, [200, 200], [20, 34], method="exact",
                dilution={"visitors": [1000, 1000], "conversions": [60, 74]})
    assert r.dilution.effects[0].estimate == pytest.approx((34 - 20) / 200 * 0.2)


@pytest.mark.parametrize("dilution, message", [
    ({"visitors": [1000, 10000], "conversions": [
     600, 640]}, "exceed its 1000 assigned"),
    ({"visitors": [10000, 10000], "conversions": [
     100, 640]}, "exceed its 100 conversions"),
    ({"visitors": [2100, 10000], "conversions": [400, 640]}, "untriggered users"),
    ({"visitors": [10000, 10000, 10000], "conversions": [600, 640, 600]}, "3 arms"),
    ({"visitors": [10000, 10000], "conversions": [
     600, 20000]}, "exceed the 10000 assigned"),
])
def test_refusals(dilution, message):
    with pytest.raises(ValueError, match=message):
        analyze(V2, [2000, 2000], [200, 240], dilution=dilution)


def test_other_methods_refused():
    with pytest.raises(ValueError, match="fixed-horizon primary"):
        analyze(V2, [2000, 2000], [200, 240], method="bayesian",
                dilution={"visitors": [10000, 10000], "conversions": [600, 640]})


def test_plan():
    base = dict(primary_metric="conv", variants=V2,
                method="fixed", planned_visitors=4000)
    plan, declared = AnalysisPlan(**base), AnalysisPlan(**base, trigger=True)
    kw = dict(dilution={"visitors": [10000, 10000], "conversions": [600, 640]})
    r = analyze(V2, [2000, 2000], [200, 240], plan=plan, **kw)
    assert RiskFlag.OPTIONS_CHANGED in r.risk_flags
    assert [d.field for d in r.plan_check.deviations] == ["trigger"]
    ok = analyze(V2, [2000, 2000], [200, 240], plan=declared, **kw)
    assert ok.plan_check.follows_plan
    assert "trigger" not in plan.canonical() and "trigger" in declared.canonical()


def test_round_trip():
    r = analyze(V2, [2000, 2000], [200, 240], options={"alternative": "greater"},
                dilution={"visitors": [10000, 10000], "conversions": [600, 640]})
    assert from_json("AnalysisResult", to_json(r)).dilution == r.dilution
