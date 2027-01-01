"""The complier average causal effect: analyze(exposure=...) (roadmap item C2.4)."""

import math

import numpy as np
import pytest

from foe import analyze
from foe.core.models import AnalysisPlan, Exposure, RiskFlag
from foe.schemas import from_json, to_json
from foe.stats.distributions import norm

V2 = ["A", "B"]


def _units(n, conversions, exposed, exposed_conversions):
    """Unit-level rows (z, w, y) for one arm."""
    w = np.r_[np.ones(exposed), np.zeros(n - exposed)]
    y = np.r_[np.ones(exposed_conversions), np.zeros(exposed - exposed_conversions),
              np.ones(conversions - exposed_conversions),
              np.zeros(n - exposed - (conversions - exposed_conversions))]
    return w, y


def _tsls(arms):
    """Two-stage least squares of y on w with z as the instrument, HC0 standard error."""
    rows = [(z,) + _units(*a) for z, a in enumerate(arms)]
    z = np.concatenate([np.full(len(w), z) for z, w, _ in rows])
    w = np.concatenate([w for _, w, _ in rows])
    y = np.concatenate([y for _, _, y in rows])
    Z = np.c_[np.ones_like(z), z]
    X = np.c_[np.ones_like(w), w]
    beta = np.linalg.solve(Z.T @ X, Z.T @ y)
    u = y - X @ beta
    bread = np.linalg.inv(Z.T @ X)
    meat = (Z * u[:, None] ** 2).T @ Z
    cov = bread @ meat @ bread.T
    return beta[1], math.sqrt(cov[1, 1])


def test_hand_computed_case():
    # Control: 100 users, 10 conversions, nobody exposed. Challenger: 100 users, 15
    # conversions, 40 exposed of whom 9 convert.
    r = analyze(V2, [100, 100], [10, 15],
                exposure=Exposure(exposed=[0, 40], exposed_conversions=[0, 9]))
    e = r.complier_effect.effects[0]
    assert r.complier_effect.one_sided
    assert e.complier_share == pytest.approx(0.4)
    assert e.estimate == pytest.approx(0.05 / 0.4)
    assert e.complier_rate_variant == pytest.approx(0.09 / 0.4)
    assert e.complier_rate_control == pytest.approx((0.10 - 0.06) / 0.4)
    assert e.estimate_relative == pytest.approx(0.225 / 0.1 - 1)
    assert e.p_value == r.comparisons[0].p_value
    assert e.alpha_side == pytest.approx(0.025)


@pytest.mark.parametrize("arms", [
    [(20000, 1000, 0, 0), (20000, 1100, 4000, 300)],
    [(5000, 400, 300, 60), (6000, 520, 2400, 250)],
    [(800, 40, 0, 0), (900, 60, 90, 15)],
])
def test_estimate_and_wald_se_match_two_stage_least_squares(arms):
    r = analyze(V2, [a[0] for a in arms], [a[1] for a in arms],
                exposure={"exposed": [a[2] for a in arms],
                          "exposed_conversions": [a[3] for a in arms]})
    e = r.complier_effect.effects[0]
    beta, se = _tsls(arms)
    assert e.estimate == pytest.approx(beta, rel=1e-10)
    assert e.wald_se == pytest.approx(se, rel=1e-10)


def test_interval_is_the_inverted_test():
    arms = [(20000, 1000, 0, 0), (20000, 1100, 4000, 300)]
    r = analyze(V2, [20000, 20000], [1000, 1100],
                exposure={"exposed": [0, 4000], "exposed_conversions": [0, 300]})
    e = r.complier_effect.effects[0]
    z = norm.ppf(1 - e.alpha_side)
    y0, y1, w1 = 1000 / 20000, 1100 / 20000, 4000 / 20000
    v_y = y0 * (1 - y0) / 20000 + y1 * (1 - y1) / 20000
    v_w = w1 * (1 - w1) / 20000
    c_yw = (300 / 20000 - y1 * w1) / 20000
    for b in e.ci:
        stat = (y1 - y0 - b * w1) ** 2 / (v_y - 2 * b * c_yw + b * b * v_w)
        assert stat == pytest.approx(z * z, rel=1e-9)
    assert e.first_stage_f == pytest.approx(w1 * w1 / v_w)
    del arms


def test_full_compliance_gives_the_unpooled_itt_interval():
    r = analyze(V2, [10000, 10000], [500, 580],
                exposure={"exposed": [0, 10000], "exposed_conversions": [0, 580]})
    e = r.complier_effect.effects[0]
    y0, y1 = 0.05, 0.058
    half = norm.ppf(1 - e.alpha_side) * math.sqrt(y0 * \
                    (1 - y0) / 1e4 + y1 * (1 - y1) / 1e4)
    assert e.estimate == pytest.approx(y1 - y0)
    assert e.ci[0] == pytest.approx(y1 - y0 - half, rel=1e-9)
    assert e.ci[1] == pytest.approx(y1 - y0 + half, rel=1e-9)
    assert e.first_stage_f == math.inf


@pytest.mark.parametrize("conv", [1000, 1040, 1060, 1100, 960])
def test_interval_excludes_zero_iff_the_unpooled_test_rejects(conv):
    r = analyze(V2, [20000, 20000], [1000, conv],
                exposure={"exposed": [0, 3000], "exposed_conversions": [0, 150 + conv - 1000]})
    e = r.complier_effect.effects[0]
    y0, y1 = 0.05, conv / 20000
    zstat = abs(y1 - y0) / math.sqrt(y0 * (1 - y0) / 2e4 + y1 * (1 - y1) / 2e4)
    rejects = zstat > norm.ppf(1 - e.alpha_side)
    assert (e.ci[0] > 0 or e.ci[1] < 0) == rejects


def test_weak_first_stage_is_unbounded_and_flagged():
    r = analyze(V2, [2000, 2000], [100, 104],
                exposure={"exposed": [100, 104], "exposed_conversions": [10, 12]})
    e = r.complier_effect.effects[0]
    assert not e.ci_bounded and e.ci == (-math.inf, math.inf)
    assert RiskFlag.WEAK_INSTRUMENT in r.risk_flags
    assert not r.complier_effect.one_sided


def test_equal_exposure_has_no_estimate():
    r = analyze(V2, [2000, 2000], [100, 110],
                exposure={"exposed": [100, 100], "exposed_conversions": [10, 12]})
    e = r.complier_effect.effects[0]
    assert e.estimate is None and e.wald_se is None and e.complier_rate_control is None
    assert e.first_stage_f == 0.0 and not e.ci_bounded


def test_one_sided_alternatives():
    kw = dict(exposure={"exposed": [0, 4000], "exposed_conversions": [0, 300]})
    two = analyze(V2, [20000, 20000], [1000, 1100], **kw).complier_effect.effects[0]
    up = analyze(V2, [20000, 20000], [1000, 1100], options={"alternative": "greater"},
                 **kw).complier_effect.effects[0]
    down = analyze(V2, [20000, 20000], [1000, 1100], options={"alternative": "less"},
                   **kw).complier_effect.effects[0]
    assert up.ci[1] == math.inf and down.ci[0] == -math.inf
    assert up.alpha_side == pytest.approx(
        0.05) and two.alpha_side == pytest.approx(0.025)
    assert up.ci[0] > two.ci[0]
    assert up.ci_relative[1] == math.inf


def test_several_challengers_use_the_per_comparison_level():
    r = analyze(["A", "B", "C"], [20000] * 3, [1000, 1100, 1040],
                exposure={"exposed": [0, 4000, 3000], "exposed_conversions": [0, 300, 230]})
    effects = r.complier_effect.effects
    assert [e.variant for e in effects] == ["B", "C"]
    level = r.analysis_settings.alpha_per_comparison
    assert all(e.alpha_side == pytest.approx(level / 2) for e in effects)
    assert [e.p_value for e in effects] == [c.p_value for c in r.comparisons]


def test_exact_primary():
    r = analyze(V2, [300, 300], [30, 45], method="exact",
                exposure={"exposed": [0, 150], "exposed_conversions": [0, 25]})
    e = r.complier_effect.effects[0]
    assert e.estimate == pytest.approx((45 - 30) / 300 / 0.5)
    assert e.p_value == r.comparisons[0].p_value


def test_decision_and_recommendation_unchanged():
    plain = analyze(V2, [20000, 20000], [1000, 1100], recommend=True)
    r = analyze(V2, [20000, 20000], [1000, 1100], recommend=True,
                exposure={"exposed": [0, 4000], "exposed_conversions": [0, 300]})
    assert r.comparisons == plain.comparisons
    assert r.recommendation == plain.recommendation


@pytest.mark.parametrize("exposure, message", [
    ({"exposed": [0, 30000], "exposed_conversions": [0, 10]},
     "exceed its 20000 visitors"),
    ({"exposed": [0, 4000], "exposed_conversions": [
     0, 2000]}, "exceed its 1100 conversions"),
    ({"exposed": [0, 19990], "exposed_conversions": [0, 0]}, "unexposed users"),
    ({"exposed": [0, 4000, 1], "exposed_conversions": [0, 1, 0]}, "3 arms"),
    ({"exposed": [0, 40], "exposed_conversions": [0, 41]}, "exceed the 40 exposed"),
])
def test_refusals(exposure, message):
    with pytest.raises(ValueError, match=message):
        analyze(V2, [20000, 20000], [1000, 1100], exposure=exposure)


@pytest.mark.parametrize("method, extra", [
    ("bayesian", {}),
    ("group_sequential", {"options": {"max_visitors": 40000}}),
])
def test_other_methods_refused(method, extra):
    with pytest.raises(ValueError, match="fixed-horizon primary"):
        analyze(V2, [20000, 20000], [1000, 1100], method=method,
                exposure={"exposed": [0, 4000], "exposed_conversions": [0, 300]}, **extra)


def test_plan():
    base = dict(primary_metric="conv", variants=V2,
                method="fixed", planned_visitors=40000)
    plan = AnalysisPlan(**base)
    declared = AnalysisPlan(**base, exposure=True)
    kw = dict(exposure={"exposed": [0, 4000], "exposed_conversions": [0, 300]})
    r = analyze(V2, [20000, 20000], [1000, 1100], plan=plan, **kw)
    assert RiskFlag.OPTIONS_CHANGED in r.risk_flags
    assert [d.field for d in r.plan_check.deviations] == ["exposure"]
    ok = analyze(V2, [20000, 20000], [1000, 1100], plan=declared, **kw)
    assert ok.plan_check.follows_plan and RiskFlag.OPTIONS_CHANGED not in ok.risk_flags
    # A plan without the field keeps its hash: it is left out of the canonical form.
    assert "exposure" not in plan.canonical()
    assert "exposure" in declared.canonical()


def test_round_trip_and_infinite_ends():
    r = analyze(V2, [2000, 2000], [100, 104],
                exposure={"exposed": [100, 104], "exposed_conversions": [10, 12]})
    back = from_json("AnalysisResult", to_json(r))
    assert back.complier_effect == r.complier_effect


def test_challenger_less_exposed_by_chance_is_reported():
    # A weak first stage can draw the challenger below the control: the estimate is still
    # defined, and the set is unbounded.
    r = analyze(V2, [5000, 5000], [250, 255],
                exposure={"exposed": [260, 250], "exposed_conversions": [20, 19]})
    e = r.complier_effect.effects[0]
    assert e.complier_share < 0 and e.estimate == pytest.approx(
        (5 / 5000) / (-10 / 5000))
    assert not e.ci_bounded and RiskFlag.WEAK_INSTRUMENT in r.risk_flags
