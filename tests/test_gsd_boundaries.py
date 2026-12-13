"""
Group-sequential boundaries (roadmap item C1.8,
docs/dev/derivations/group-sequential-boundaries.md).

- Published boundary tables (Reboussin, DeMets, Kim & Lan 1996): held to 2e-4, because the
  published values come from a trapezoidal-rule program and differ from the converged values
  by up to 1.2e-4.
- An independent check: the exit probabilities of the computed boundaries by direct
  multivariate-normal integration (no recursion), to 1e-5.
- The engine's rules: Sidak level across challengers, looks and information, the final look,
  stopping, one-sided tests.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal, norm

from foe.core.models import AlternativeHypothesis
from foe.sequential import GSDEngine, GSDSpendingMethod
from foe.sequential import TestType as SeqTestType
from foe.stats.group_sequential import (
    ErrorSpendingBoundary,
    boundaries,
    obrien_fleming_spent,
    pocock_spent,
)

OF = GSDSpendingMethod.OBRIEN_FLEMING
POC = GSDSpendingMethod.POCOCK
TWO = AlternativeHypothesis.TWO_SIDED
GREATER = AlternativeHypothesis.GREATER
LESS = AlternativeHypothesis.LESS


def _of2(t, alpha=0.05):
    return [2 * obrien_fleming_spent(x, alpha / 2) for x in t]


# --------------------------------------------------------------------------- #
#  Published tables                                                           #
# --------------------------------------------------------------------------- #

PUBLISHED = [
    # (times, cumulative alpha, sides, published boundaries)
    ([0.2, 0.4, 0.6, 0.8, 1.0], _of2([0.2, 0.4, 0.6, 0.8, 1.0]), 2,
     [4.8769, 3.3569, 2.6803, 2.2898, 2.0310]),
    ([0.1, 0.4, 0.75, 1.0], _of2([0.1, 0.4, 0.75, 1.0]), 2,
     [6.9914, 3.3569, 2.3449, 2.0125]),
    ([1 / 3, 2 / 3, 1.0], _of2([1 / 3, 2 / 3, 1.0]), 2,
     [3.7103, 2.5114, 1.9930]),
    ([0.2, 0.4, 0.6, 0.8, 1.0], [pocock_spent(x, 0.05) for x in [0.2, 0.4, 0.6, 0.8, 1.0]], 1,
     [2.1762, 2.1437, 2.1132, 2.0895, 2.0709]),
    ([0.2292, 0.3333], [0.05 * 0.2292, 0.05 * 0.3333], 2,
     [2.5284, 2.6098]),
]


@pytest.mark.parametrize("times, spent, sides, published", PUBLISHED)
def test_published_tables(times, spent, sides, published):
    got = boundaries(times, spent, sides)
    assert np.max(np.abs(got - np.array(published))) < 2e-4


def test_information_scale_does_not_matter():
    t = [0.1, 0.4, 0.75, 1.0]
    a = boundaries(t, _of2(t))
    b = boundaries([1000 * x for x in t], _of2(t))
    assert np.allclose(a, b, atol=1e-9)


# --------------------------------------------------------------------------- #
#  Independent check: multivariate-normal integration                         #
# --------------------------------------------------------------------------- #

def _cov(info):
    info = np.asarray(info, float)
    return np.sqrt(np.minimum.outer(info, info) / np.maximum.outer(info, info))


def _continue_prob(info, c, sides):
    """P(no crossing at any look) by direct multivariate-normal integration."""
    k = len(info)
    upper = np.array(c, float)
    lower = -upper if sides == 2 else np.full(k, -np.inf)
    # Accuracy arguments on cdf(), not on the frozen distribution: scipy < 1.16 rejects them
    # there (the minimum-versions CI job runs scipy 1.15).
    return multivariate_normal.cdf(upper, mean=np.zeros(k), cov=_cov(info), maxpts=2_000_000,
                                   abseps=1e-8, releps=1e-8, lower_limit=lower)


@pytest.mark.parametrize("info, spend, sides", [
    ([1, 2, 3], "of", 2),
    ([0.15, 0.5, 1.0], "of", 2),
    ([1, 2, 3, 4], "poc", 2),
    ([0.3, 0.45, 1.0], "poc", 1),
    ([0.25, 0.7, 1.0], "of", 1),
])
def test_exit_probabilities_match_multivariate_normal(info, spend, sides):
    t = np.asarray(info, float) / info[-1]
    if spend == "of":
        spent = _of2(t) if sides == 2 else [obrien_fleming_spent(x, 0.05) for x in t]
    else:
        spent = [pocock_spent(x, 0.05) for x in t]
    c = boundaries(info, spent, sides)
    for k in range(1, len(info) + 1):
        crossed_by_k = 1.0 - _continue_prob(info[:k], c[:k], sides)
        assert crossed_by_k == pytest.approx(spent[k - 1], abs=1e-5)


def test_first_look_is_the_normal_quantile():
    assert boundaries([1.0], [0.01])[0] == pytest.approx(norm.ppf(1 - 0.005), abs=1e-12)
    assert boundaries([1.0], [0.01], sides=1)[0] == pytest.approx(norm.ppf(0.99), abs=1e-12)


def test_no_spending_gives_infinite_boundary():
    c = boundaries([1, 2, 3], [0.0, 0.0, 0.05])
    assert math.isinf(c[0]) and math.isinf(c[1])
    assert c[2] == pytest.approx(norm.ppf(1 - 0.025), abs=1e-9)


def test_recursion_rejects_bad_input():
    rec = ErrorSpendingBoundary()
    rec.add_look(1.0, 0.01)
    with pytest.raises(ValueError):
        rec.add_look(1.0, 0.02)
    with pytest.raises(ValueError):
        rec.add_look(2.0, 0.005)
    with pytest.raises(ValueError):
        ErrorSpendingBoundary(sides=3)


# --------------------------------------------------------------------------- #
#  Spending functions                                                          #
# --------------------------------------------------------------------------- #

def test_two_sided_obrien_fleming_is_per_side():
    spent = GSDEngine.lan_demets_alpha_spent(0.05, 0.5, OF)
    assert spent == pytest.approx(2 * (2 - 2 * norm.cdf(norm.ppf(1 - 0.0125) / math.sqrt(0.5))))
    assert spent == pytest.approx(0.00305, abs=1e-5)
    one = GSDEngine.lan_demets_alpha_spent(0.05, 0.5, OF, GREATER)
    assert one == pytest.approx(2 - 2 * norm.cdf(norm.ppf(1 - 0.025) / math.sqrt(0.5)))


@pytest.mark.parametrize("method", [OF, POC])
@pytest.mark.parametrize("alt", [TWO, GREATER, LESS])
def test_spending_ends_at_alpha(method, alt):
    assert GSDEngine.lan_demets_alpha_spent(0.05, 0.0, method, alt) == 0.0
    assert GSDEngine.lan_demets_alpha_spent(0.05, 1.0, method, alt) == pytest.approx(0.05)
    assert GSDEngine.lan_demets_alpha_spent(0.05, 1.7, method, alt) == pytest.approx(0.05)


def test_pocock_forms_agree():
    for t in (0.1, 0.5, 0.9):
        two = GSDEngine.lan_demets_alpha_spent(0.05, t, POC)
        one = GSDEngine.lan_demets_alpha_spent(0.05, t, POC, GREATER)
        assert two == pytest.approx(one)


# --------------------------------------------------------------------------- #
#  Engine                                                                     #
# --------------------------------------------------------------------------- #

def _frame(arms, days, daily=1000):
    """arms: {name: daily conversion count}; equal daily visitors per arm."""
    rows = []
    for d in range(1, days + 1):
        for name, conv in arms.items():
            rows.append(dict(measurement_date=pd.Timestamp(2026, 1, d), variant_name=name,
                             visitors=daily * d, conversions=int(conv * d)))
    return pd.DataFrame(rows)


def _looks(trajectories):
    """All looks of all challengers as one frame (variant_name first)."""
    return pd.concat([t.to_frame() for t in trajectories], ignore_index=True)


def _run(df, max_visitors, **kw):
    return _looks(GSDEngine().process_test_trajectory(
        df, SeqTestType.MULTI_SAMPLE, 0.05, max_visitors, **kw))


def test_equal_looks_give_the_published_boundaries():
    out = _run(_frame({"Control": 50, "B": 50}, 5), 10_000)
    assert np.max(np.abs(out["z_bound"].values
                         - [4.8769, 3.3569, 2.6803, 2.2898, 2.0310])) < 2e-4
    assert list(out["status"]) == ["continue"] * 4 + ["cap_reached"]
    assert out["alpha_spent"].iloc[-1] == pytest.approx(0.05)


def test_sidak_level_across_challengers():
    out = _run(_frame({"Control": 50, "B": 50, "C": 50, "D": 50}, 5), 10_000)
    level = 1 - 0.95 ** (1 / 3)
    for _, g in out.groupby("variant_name"):
        assert g["alpha_spent"].iloc[-1] == pytest.approx(level)
        assert g["z_bound"].iloc[-1] > 2.0310


def test_stopping_is_final():
    # B far ahead early, then the arms converge: the status stays significant.
    rows = []
    for d in range(1, 7):
        n = 2000 * d
        conv_b = 160 if d == 1 else 160 + 100 * (d - 1)
        rows += [dict(measurement_date=d, variant_name="Control", visitors=n, conversions=100 * d),
                 dict(measurement_date=d, variant_name="B", visitors=n, conversions=conv_b)]
    out = _run(pd.DataFrame(rows), 24_000, spending_method=POC)
    status = list(out["status"])
    first = status.index("significant")
    assert first == 0
    assert all(s == "significant" for s in status[first:])
    later = out.iloc[first:]
    assert (later["z_bound"] == later["z_bound"].iloc[0]).all()
    assert abs(out["z_score"].iloc[-1]) < later["z_bound"].iloc[0]


def test_final_look_and_rows_past_the_cap():
    out = _run(_frame({"Control": 50, "B": 50}, 7), 10_000)
    # t reaches 1 on day 5; days 6 and 7 repeat the final look.
    assert list(out["status"]) == ["continue"] * 4 + ["cap_reached"] * 3
    assert out["z_bound"].iloc[4:].nunique() == 1
    assert out["alpha_spent"].iloc[4:].tolist() == pytest.approx([0.05] * 3)


def test_row_without_new_information_is_not_a_look():
    df = _frame({"Control": 50, "B": 50}, 4)
    repeat = df[df["measurement_date"] == pd.Timestamp(2026, 1, 2)].copy()
    repeat["measurement_date"] = pd.Timestamp(2026, 1, 2, 12)
    out = _run(pd.concat([df, repeat]), 10_000)
    assert len(out) == 5
    assert out["z_bound"].iloc[2] == out["z_bound"].iloc[1]
    assert out["alpha_spent"].iloc[2] == out["alpha_spent"].iloc[1]
    # The next look's boundary is computed as if the repeated row were absent.
    ref = _run(df, 10_000)
    assert out["z_bound"].iloc[3] == pytest.approx(ref["z_bound"].iloc[2])


def test_tiny_information_growth_is_not_a_look():
    df = _frame({"Control": 50, "B": 50}, 3)
    extra = df[df["measurement_date"] == pd.Timestamp(2026, 1, 2)].copy()
    extra["measurement_date"] = pd.Timestamp(2026, 1, 2, 12)
    extra["visitors"] += 1  # 0.05% more information
    out = _run(pd.concat([df, extra]), 10_000)
    assert out["z_bound"].iloc[2] == out["z_bound"].iloc[1]


def test_decreasing_counts_raise():
    df = _frame({"Control": 50, "B": 50}, 3)
    df.loc[(df["variant_name"] == "B") & (df["measurement_date"] == pd.Timestamp(2026, 1, 3)),
           "visitors"] = 500
    with pytest.raises(ValueError, match="decrease"):
        _run(df, 10_000)


@pytest.mark.parametrize("alt, conv_b, expect", [
    (GREATER, 70, "significant"),
    (GREATER, 30, "cap_reached"),
    (LESS, 30, "significant"),
    (LESS, 70, "cap_reached"),
    (TWO, 30, "significant"),
])
def test_one_sided_direction(alt, conv_b, expect):
    out = _run(_frame({"Control": 50, "B": conv_b}, 5), 10_000, alternative=alt)
    assert out["status"].iloc[-1] == expect


def test_one_sided_boundary_is_lower():
    two = _run(_frame({"Control": 50, "B": 50}, 5), 10_000)
    one = _run(_frame({"Control": 50, "B": 50}, 5), 10_000, alternative=GREATER)
    assert (one["z_bound"].values[1:] < two["z_bound"].values[1:]).all()


def test_one_sample():
    def rows(conv):
        return pd.DataFrame([dict(measurement_date=d, variant_name="B", visitors=1000 * d,
                                  conversions=conv * d) for d in range(1, 6)])
    engine = GSDEngine()
    null = _looks(engine.process_test_trajectory(rows(50), SeqTestType.ONE_SAMPLE, 0.05, 5000,
                                                 baseline_cr=0.05))
    assert np.max(np.abs(null["z_bound"].values
                         - [4.8769, 3.3569, 2.6803, 2.2898, 2.0310])) < 2e-4
    assert null["status"].iloc[-1] == "cap_reached"
    ahead = _looks(engine.process_test_trajectory(rows(70), SeqTestType.ONE_SAMPLE, 0.05, 5000,
                                                  baseline_cr=0.05))
    assert ahead["status"].iloc[-1] == "significant"


@pytest.mark.parametrize("df, max_visitors, match", [
    (pd.DataFrame(), 100, "empty"),
    (_frame({"B": 50}, 3), 10_000, "Control"),
    (_frame({"Control": 50}, 3), 10_000, "challenger"),
    (_frame({"Control": 50, "B": 50}, 3), 0, "max_visitors"),
])
def test_bad_input_raises(df, max_visitors, match):
    with pytest.raises(ValueError, match=match):
        GSDEngine().process_test_trajectory(df, SeqTestType.MULTI_SAMPLE, 0.05, max_visitors)


def test_trajectory_settings_and_counts():
    df = _frame({"Control": 50, "B": 60}, 3)
    (traj,) = GSDEngine().process_test_trajectory(
        df, SeqTestType.MULTI_SAMPLE, 0.05, 10_000, spending_method=POC, alternative=GREATER)
    s = traj.analysis_settings
    assert (s.spending_function, s.alternative, s.max_visitors) == (POC, GREATER, 10_000)
    assert traj.control_name == "Control" and traj.final is traj.looks[-1]
    assert [look.control_visitors for look in traj.looks] == [1000, 2000, 3000]
    assert [look.conversions for look in traj.looks] == [60, 120, 180]


# --------------------------------------------------------------------------- #
#  Calibration (C1.3): false-positive rate under the null                     #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("looks", [4, 10, 28])
@pytest.mark.parametrize("spend", ["of", "poc"])
def test_false_positive_rate_brownian(looks, spend):
    t = np.arange(1, looks + 1) / looks
    spent = _of2(t) if spend == "of" else [pocock_spent(x, 0.05) for x in t]
    c = boundaries(t, spent)
    rng = np.random.default_rng(20261213 + looks)
    reps = 200_000
    w = np.cumsum(rng.standard_normal((reps, looks)) * np.sqrt(np.diff(np.r_[0.0, t])), axis=1)
    fpr = (np.abs(w / np.sqrt(t)) >= c).any(axis=1).mean()
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(fpr - 0.05) < 4 * se


@pytest.mark.parametrize("spend", [OF, POC])
def test_false_positive_rate_binomial_daily(spend):
    """28 daily looks, 500 visitors per arm per day, p = 5% in both arms."""
    days, daily, p = 28, 500, 0.05
    grid = _run(_frame({"Control": 25, "B": 25}, days, daily), 2 * daily * days,
                spending_method=spend)
    c = grid["z_bound"].values
    rng = np.random.default_rng(7)
    reps = 20_000
    n = daily * np.arange(1, days + 1)
    xa = np.cumsum(rng.binomial(daily, p, (reps, days)), axis=1)
    xb = np.cumsum(rng.binomial(daily, p, (reps, days)), axis=1)
    z = GSDEngine.calculate_gsd_z_score_vectorized(
        np.broadcast_to(n, xa.shape), xb, np.broadcast_to(n, xa.shape), xa
    )
    fpr = (np.abs(z) >= c).any(axis=1).mean()
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(fpr - 0.05) < 4 * se
