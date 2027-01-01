"""``aa_check()`` (roadmap item A7; docs/dev/design/aa-checks.md, sections 3 and 5-7)."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from foe.analysis import AAStatus, AATest, aa_check, check_units
from foe.continuous import ContinuousMetricEngine
from foe.core.models import ExperimentInput, MeanSums, RiskFlag
from foe.frequentist import FrequentistEngine
from foe.schemas import from_json, to_json
from foe.srm import SRMEngine
from foe.stats.goodness_of_fit import detectable_loss
from foe.stats.multiple_testing import holm
from foe.stats.reassignment import binomial_upper_p, reassigned_sums, welch_p_values


def orders(seed, n=3000, labels=("A", "B"), p=None, buyers=0.3):
    """One row per order, and one with a missing amount for a user without orders."""
    rng = np.random.default_rng(seed)
    per_user = np.maximum(rng.geometric(0.6, n), 1)
    user = np.repeat(np.arange(n), per_user)
    buys = np.repeat(rng.random(n) < buyers, per_user)
    first = np.r_[True, user[1:] != user[:-1]]
    keep = buys | first
    amount = np.where(buys, np.ceil(4 * rng.lognormal(3, 1, user.size)) / 4, np.nan)
    variant = rng.choice(labels, n, p=p)[user]
    active = (rng.random(n) < 0.4)[user] & first
    return pd.DataFrame({"user": user, "group": variant, "revenue": amount,
                         "active": active.astype(float)})[keep].reset_index(drop=True)


def run(df, **kw):
    given = {"variant_col": "group", "metrics": ["revenue", "active"], "unit_col": "user",
             "zero_if_missing": "revenue", **kw}
    return aa_check(df, **given)


@pytest.mark.parametrize("labels", [("A", "B"), ("A", "B", "C")])
def test_equals_the_engines(labels):
    df = orders(1, labels=labels)
    r = run(df, variants=labels)
    k = len(labels)
    assert r.units == check_units(df, "user", "group", ["active"], variants=labels)
    # In aa_check's order of the units: the lognormal test's draws depend on every digit of a sum.
    text = df.fillna({"revenue": 0}).astype({"user": str})
    totals = text.groupby(["group", "user"])[["revenue", "active"]].sum()
    n = [len(totals.loc[v]) for v in labels]
    assert r.srm == SRMEngine.calculate_chi_squared(n, [1.0] * k, alpha=0.01)
    level = 0.05 / (2 * (k - 1))
    assert r.analysis_settings.alpha_per_comparison == level
    means = ContinuousMetricEngine.mean_test_from_sums(
        [MeanSums.from_values(v, totals.loc[v].revenue) for v in labels], alpha=0.05 / 2)
    revenue, active = r.metrics[:k - 1], r.metrics[k - 1:]
    for row, m in zip(revenue, means):
        assert (row.metric, row.variant_label, row.control_label) == (
            "revenue", m.variant_label, "A")
        assert row.test == {"normal": AATest.WELCH,
            "lognormal": AATest.LOGNORMAL}[m.route.value]
        assert row.p_value == pytest.approx(m.p_value, rel=1e-9)
        assert row.ci_diff == pytest.approx(m.ci_diff, rel=1e-9)
        assert row.absolute_diff == pytest.approx(row.estimate - row.control_estimate)
    x = [int(totals.loc[v].active.sum()) for v in labels]
    for j, row in enumerate(active, 1):
        one = FrequentistEngine.run_synthesis(ExperimentInput(
            visitors=[n[0], n[j]], conversions=[x[0], x[j]], confidence_level=1 - level))[0]
        assert row.test == AATest.SCORE
        assert (row.units, row.control_units) == (n[j], n[0])
        assert row.p_value == pytest.approx(one.p_value, rel=1e-12)
        assert row.ci_diff == pytest.approx(one.ci_diff, rel=1e-9)
    adjusted = holm([row.p_value for row in r.metrics])
    assert [row.adjusted_p_value for row in r.metrics] == pytest.approx(list(adjusted))
    assert from_json("AACheck", to_json(r)) == r


def test_a_correct_setup():
    r = run(orders(2))
    assert r.status == AAStatus.NO_PROBLEM_FOUND
    assert not r.risk_flags and not r.resampling
    assert f"{r.smallest_detectable_loss:.2%}" in r.conclusion
    assert (r.analysis_settings.seed, r.analysis_settings.n_samples) == (None, None)


def test_a_lost_share_of_one_variant_is_a_problem():
    df = orders(3)
    lost = (df.group == "B") & (df.user % 3 == 0)
    r = run(df[~lost])
    assert r.status == AAStatus.PROBLEM_FOUND
    assert RiskFlag.SRM_DETECTED in r.risk_flags
    assert "planned split" in r.conclusion


def test_the_split_follows_the_variants():
    df = orders(4, p=[0.8, 0.2])
    assert run(df).status == AAStatus.PROBLEM_FOUND
    assert run(df, expected_split=[4, 1]).status == AAStatus.NO_PROBLEM_FOUND
    assert run(df, expected_split=[1, 4], variants=[
               "B", "A"]).status == AAStatus.NO_PROBLEM_FOUND


def test_a_unit_in_both_variants_is_a_problem_in_a_live_test_only():
    df = orders(5)
    extra = df[df.user == 7].assign(group="A"), df[df.user == 7].assign(group="B")
    df = pd.concat([df[df.user != 7], *extra])
    live, before = run(df), run(df, period="pre_period")
    assert live.status == AAStatus.PROBLEM_FOUND
    assert before.status == AAStatus.NO_PROBLEM_FOUND
    for r in (live, before):
        assert r.risk_flags == [RiskFlag.CROSS_ARM_UNITS]
        assert "1 of 3,000 units" in r.conclusion
        assert r.metrics == run(df[df.user != 7]).metrics


def test_values_missing_in_one_variant_are_a_problem():
    df = orders(6)
    df.loc[(df.group == "B") & (df.user % 10 == 0), "active"] = np.nan
    r = run(df)
    assert r.status == AAStatus.PROBLEM_FOUND
    assert RiskFlag.BLANK_OUTCOME_IMBALANCE in r.risk_flags
    row = r.metrics[1]
    assert row.units == r.units.blank_outcomes[0].units[1] - \
        r.units.blank_outcomes[0].blank_units[1]
    assert r.metrics[0].units == r.units.arms[1].units


def test_a_difference_alone_has_its_own_status():
    df = orders(7)
    df.loc[df.group == "B", "revenue"] *= 2
    r = run(df)
    assert r.status == AAStatus.DIFFERENCE_FOUND
    assert [row.is_different for row in r.metrics] == [True, False]
    assert "5% of correct setups" in r.conclusion and "Repeat" in r.conclusion
    assert "before the experiment" in run(df, period="pre_period").conclusion


def test_a_cancelled_order_is_a_total_of_zero():
    df = pd.DataFrame({"user": [0, 0, 0, 1, 2, 3], "group": list("AAAABB"),
                       "revenue": [0.1, 0.2, -0.3, 1.0, 0.0, 1.0]})
    assert run(df, metrics="revenue").metrics[0].test == AATest.SCORE


def test_a_metric_without_variation():
    df = orders(8).assign(same=3.0).drop_duplicates("user")
    r = run(df, metrics="same", zero_if_missing=())
    assert r.metrics[0].p_value == 1.0
    assert r.risk_flags == [RiskFlag.INSUFFICIENT_VARIANCE]
    assert from_json("AACheck", to_json(r)) == r


def test_order_and_names_do_not_matter():
    df = orders(9, buyers=0.1)
    df["revenue"] = (df.revenue / 3).round(2)
    base = run(df, resamples=200, seed=1)
    shuffled = run(df.sample(frac=1, random_state=1), resamples=200, seed=1)
    assert shuffled.analysis_settings == base.analysis_settings
    assert shuffled.metrics == base.metrics and shuffled.resampling == base.resampling
    assert base.metrics[0].test == AATest.LOGNORMAL
    renamed = df.replace({"group": {"A": "x", "B": "y"}}
                         ).rename(columns={"revenue": "z"})
    r = run(renamed, metrics=["z", "active"],
            zero_if_missing="z", resamples=200, seed=1)
    assert r.analysis_settings == base.analysis_settings
    assert [m.p_value for m in r.metrics] == [m.p_value for m in base.metrics]


def test_the_seed_reproduces_the_resampling():
    df = orders(10)
    r = run(df, resamples=300)
    again = run(df, resamples=300, seed=r.analysis_settings.seed)
    assert r == again
    assert r.analysis_settings.n_samples == 300
    alone = run(df, metrics="revenue", resamples=300, seed=r.analysis_settings.seed)
    assert alone.resampling[0].rejections == r.resampling[0].rejections


def test_resampled_rates():
    r = run(orders(11, labels=("A", "B", "C")), resamples=2000, seed=1)
    assert [(x.metric, x.variant_label) for x in r.resampling] == [
        ("revenue", "B"), ("revenue", "C"), ("active", "B"), ("active", "C")]
    for x in r.resampling:
        assert x.rate == x.rejections / 2000
        assert x.ci_rate[0] < x.rate < x.ci_rate[1]
        assert x.p_value == pytest.approx(
            stats.binomtest(x.rejections, 2000, 0.05, alternative="greater").pvalue)
        assert 0.03 < x.rate < 0.07
    assert [x.test for x in r.resampling] == [AATest.WELCH] * 2 + [AATest.SCORE] * 2


def test_a_test_per_row_is_found_out():
    rng = np.random.default_rng(12)
    n = rng.geometric(0.4, 2000)
    user = np.repeat(np.arange(2000), n)
    size = np.exp(rng.normal(0, 0.6, 2000)[user] + rng.normal(4, 0.5, user.size))
    df = pd.DataFrame({"user": user, "group": np.array(
        ["A", "B"])[user % 2], "size": size})
    per = {u: aa_check(df, "group", "size", "user", resamples=1000, resample_per=u, seed=1)
           for u in ("unit", "row")}
    assert per["unit"].resampling[0].rate < 0.08 and not per["unit"].risk_flags
    assert per["row"].resampling[0].rate > 0.15
    assert per["row"].risk_flags == [RiskFlag.RESAMPLED_RATE_ABOVE_ALPHA]
    assert per["row"].status == per["unit"].status == AAStatus.NO_PROBLEM_FOUND
    assert "per row" in per["row"].conclusion


def test_reassigned_sums_equal_a_plain_loop():
    """The same distribution as assigning every unit by itself, shared rows included."""
    rng = np.random.default_rng(13)
    y = np.r_[np.zeros(200), np.repeat([1.0, 2.5], 20), rng.lognormal(0, 1, 60)]
    columns, shares = np.column_stack([np.ones(y.size), y, y * y]), [0.5, 0.3, 0.2]
    blocks = list(reassigned_sums(columns, shares, 4000, np.random.default_rng(1)))
    fast = np.concatenate(blocks)
    assert fast.shape == (4000, 3, 3) and len(blocks) == 8
    np.testing.assert_allclose(
        fast.sum(axis=1), np.tile(columns.sum(axis=0), (4000, 1)))
    arm = rng.choice(3, size=(4000, y.size), p=shares)
    plain = np.stack([(arm == j).astype(float) @ columns for j in range(3)], axis=1)
    for j in range(3):
        for c in range(3):
            assert stats.ks_2samp(fast[:, j, c], plain[:, j, c]).pvalue > 1e-3


def test_welch_p_values_equal_the_reference():
    rng = np.random.default_rng(14)
    pairs = [(rng.lognormal(0, 1, 30), rng.lognormal(0, 1, 12)) for _ in range(20)]
    sums = [np.array([(x.size, x.sum(), (x * x).sum())
                     for x in side]).T for side in zip(*pairs)]
    expected = [stats.ttest_ind(a, b, equal_var=False).pvalue for a, b in pairs]
    np.testing.assert_allclose(welch_p_values(*sums[0], *sums[1]), expected, rtol=1e-9)
    one = [np.array([v]) for v in (1.0, 2.0, 4.0)]
    assert welch_p_values(*one, *(s[:1] for s in sums[1])) == 1.0


def test_binomial_upper_p():
    for x in (0, 1, 7, 20):
        assert binomial_upper_p(x, 20, 0.05) == pytest.approx(
            stats.binom.sf(x - 1, 20, 0.05))


@pytest.mark.parametrize("n, shares", [(18_000, [1, 1]), (30_000, [4, 1]), (50_000, [2, 1, 1])])
def test_detectable_loss_has_the_power_it_states(n, shares):
    q = np.array(shares) / sum(shares)
    loss = detectable_loss(n, shares, 0.01, 0.8)
    crit = stats.chi2.ppf(0.99, q.size - 1)
    power = []
    for j in range(q.size):
        p = np.where(np.arange(q.size) == j, q * (1 - loss), q)
        p /= p.sum()
        power.append(stats.ncx2.sf(crit, q.size - 1, n * ((p - q) ** 2 / q).sum()))
    assert min(power) == pytest.approx(0.8, abs=1e-6)
    counts = np.random.default_rng(1).multinomial(n, p, size=20_000)
    found = (((counts - n * q) ** 2 / (n * q)).sum(axis=1) > crit).mean()
    assert found == pytest.approx(power[-1], abs=0.02)


def test_detectable_loss_of_a_tiny_sample():
    assert detectable_loss(9, [1, 1], 0.01, 0.8) is None
    tiny = pd.DataFrame({"user": range(6), "group": list(
        "AAABBB"), "y": [1.0, 2, 3, 2, 3, 5]})
    r = aa_check(tiny, "group", "y", "user")
    assert r.smallest_detectable_loss is None and "too small" in r.conclusion


@pytest.mark.parametrize("kw, message", [
    ({"metrics": []}, "at least one column"),
    ({"metrics": ["revenue", "revenue"]}, "each once"),
    ({"metrics": "active"}, "not in metrics"),
    ({"metrics": "nope", "zero_if_missing": ()}, "lacks the columns"),
    ({"metrics": "group", "zero_if_missing": ()}, "not numeric"),
    ({"alpha": 1.0}, "alpha"),
    ({"resamples": -1}, "resamples"),
    ({"expected_split": [1, 1, 1]}, "expected_split"),
    ({"expected_split": [1, 0]}, "expected_split"),
    ({"period": "later"}, "later"),
    ({"variants": ["A", "Z"]}, "No row"),
])
def test_refusals(kw, message):
    with pytest.raises(ValueError, match=message):
        run(orders(15, n=200), **kw)


def test_refuses_infinite_values_and_too_few_units():
    df = orders(16, n=200)
    with pytest.raises(ValueError, match="infinite"):
        run(df.assign(active=math.inf))
    with pytest.raises(ValueError, match="at least 2 units"):
        run(df.assign(active=df.active.where(df.group == "A")))
