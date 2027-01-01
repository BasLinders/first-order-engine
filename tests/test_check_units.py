"""``check_units()`` (roadmap item A8; docs/dev/design/aa-checks.md, section 4)."""

import functools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from foe.analysis import check_units, units
from foe.analysis.units import _missingness_test
from foe.stats.boschloo_rare import boschloo_rare_p
from foe.schemas import from_json, to_json


def rows(**columns):
    return pd.DataFrame(columns)


def simulated(seed, n=3000, labels=("A", "B", "C")):
    rng = np.random.default_rng(seed)
    unit = pd.Series([f"u{i}" for i in rng.integers(0, n // 2, n)], dtype=object)
    unit[rng.random(n) < 0.02] = None
    unit[rng.random(n) < 0.01] = "  "
    variant = pd.Series(rng.choice([*labels, "Other"], n,
                        p=[0.4, 0.3, 0.25, 0.05]), dtype=object)
    variant[rng.random(n) < 0.01] = np.nan
    y = np.where(rng.random(n) < 0.1, np.nan, 1.0)
    return rows(user=unit, group=variant, score=y)


@pytest.mark.parametrize("seed", range(3))
def test_counts_equal_a_plain_count(seed):
    df, labels = simulated(seed), ["C", "A", "B"]
    r = check_units(df, "user", "group", ["score"], variants=labels)
    listed = df[df.group.isin(labels)]
    good = listed[listed.user.notna() & (listed.user.str.strip() != "")]
    seen = good.groupby("user").group.agg(
        lambda g: tuple(v for v in labels if v in set(g)))
    per_pair = good.groupby(["user", "group"]).size()
    assert (r.rows, r.other_rows, r.units) == (
        len(df), len(df) - len(listed), seen.size)
    assert {tuple(s.variants): s.units for s in r.seen} == seen.value_counts().to_dict()
    assert r.cross_arm_units == (seen.str.len() > 1).sum()
    assert r.cross_arm_share == r.cross_arm_units / r.units
    assert r.duplicate_units == per_pair[per_pair > 1].reset_index().user.nunique()
    assert r.largest_unit_rows == good.user.value_counts().max()
    assert r.blank_unit_rows == len(listed) - len(good)
    single = good[good.user.map(seen.str.len()) == 1]
    lost = single.groupby(["group", "user"]).score.agg(lambda s: s.isna().any())
    for j, (arm, label) in enumerate(zip(r.arms, labels)):
        mine = good[good.group == label]
        assert (arm.variant, arm.rows) == (label, (df.group == label).sum())
        assert arm.units == mine.user.nunique()
        assert arm.cross_arm_units == sum(label in s and len(s) > 1 for s in seen)
        assert arm.duplicate_units == (per_pair.xs(label, level="group") > 1).sum()
        assert arm.blank_unit_rows == arm.rows - len(mine)
        assert r.blank_outcomes[0].units[j] == lost[label].size
        assert r.blank_outcomes[0].blank_units[j] == lost[label].sum()


def test_clean_data():
    df = rows(id=range(1000), v=["A", "B"] * 500, y=1.0)
    r = check_units(df, "id", "v", "y", one_row_per_unit=True)
    assert r.risk_flags == [] and r.conclusion == "No problem found in the assignment of 1,000 units."
    assert [s.model_dump() for s in r.seen] == [
        {"variants": ["A"], "units": 500}, {"variants": ["B"], "units": 500}]
    assert from_json("UnitCheck", to_json(r)) == r


def test_flags():
    df = rows(id=["a", "a", "b", "c", "c", None, "d"],
              v=["A", "B", "A", "B", "B", "A", "A"])
    r = check_units(df, "id", "v")
    assert r.risk_flags == ["cross_arm_units",
        "blank_unit_ids"] and r.duplicate_units == 1
    assert not any(f.is_gating for f in r.risk_flags)
    assert "1 of 4 units (25.00%) were seen in more than one variant" in r.conclusion
    r = check_units(df, "id", "v", one_row_per_unit=True)
    assert r.risk_flags == ["cross_arm_units", "duplicate_units", "blank_unit_ids"]


def test_missing_outcomes():
    y = np.ones(4000)
    y[:100] = np.nan  # all in A
    df = rows(id=range(4000), v=["A"] * 2000 + ["B"] * 2000, y=y, z=1.0)
    r = check_units(df, "id", "v", ["y", "z"])
    bad, good = r.blank_outcomes
    assert bad.is_imbalanced and bad.blank_units == [
        100, 0] and bad.test == "chi_square"
    assert not good.is_imbalanced and good.p_value == 1.0
    assert r.risk_flags == ["blank_outcome_imbalance"] and r.risk_flags[0].is_gating


def test_missingness_p_values():
    x, n = [60, 90, 75], [2000, 2100, 1900]
    test, stat, p = _missingness_test(x, n)
    expected = chi2_contingency([x, [b - a for a, b in zip(x, n)]], correction=False)
    assert test == "chi_square"
    assert (stat, p) == (pytest.approx(expected.statistic),
            pytest.approx(expected.pvalue))
    test, _, p = _missingness_test([2, 3], [20000, 1000])
    assert test == "exact" and p == boschloo_rare_p(2, 20000, 3, 1000)
    assert _missingness_test([1, 1, 1], [100, 100, 100])[2] == 1.0


@pytest.mark.parametrize("n", [(2000, 2000), (20000, 1000), (10000, 2000, 500)])
@pytest.mark.parametrize("missing", [3, 10, 60])
def test_missingness_test_keeps_its_level(n, missing, monkeypatch):
    # Three arms repeat the same arm-against-the-rest tables many times.
    monkeypatch.setattr(units, "boschloo_rare_p",
                        functools.lru_cache(None)(boschloo_rare_p))
    rng = np.random.default_rng(missing)
    draws = rng.binomial(n, missing / sum(n), size=(4000, len(n)))
    table, count = np.unique(draws, axis=0, return_counts=True)
    rejects = [_missingness_test(x.tolist(), list(n))[2] < 0.01 for x in table]
    assert np.dot(rejects, count) / 4000 < 0.0165  # 1% and 4 standard errors


def test_hash_ignores_row_order_and_labels():
    df = simulated(1)
    base = check_units(df, "user", "group", ["score"], variants=["A", "B", "C"])
    shuffled = check_units(df.sample(frac=1, random_state=1), "user", "group", ["score"],
                           variants=["A", "B", "C"])
    assert shuffled == base
    renamed = check_units(df.replace({"group": {"A": "x", "B": "y", "C": "z"}}), "user", "group",
                          ["score"], variants=["x", "y", "z"])
    assert renamed.analysis_settings.input_hash == base.analysis_settings.input_hash


def test_ids_of_any_type():
    for ids in ([1, 1, 2, 3], [1.0, 1.0, np.nan, 3.0], pd.Categorical(["a", "a", "b", "c"])):
        r = check_units(rows(id=ids, v=[0, 1, 0, 1]), "id", "v")
        assert r.variants == ["0", "1"] and r.cross_arm_units == 1


def test_every_unit_in_both_arms():
    r = check_units(rows(id=[1, 1], v=["A", "B"], y=[1, None]), "id", "v", ["y"])
    assert r.cross_arm_share == 1.0 and r.blank_outcomes[0].p_value == 1.0


@pytest.mark.parametrize("kw, match", [
    ({"unit_col": "user"}, "lacks the columns"),
    ({"variants": ["A", "A"]}, "unique"),
    ({"variants": ["A"]}, "2 to 50 variants"),
    ({"variants": ["A", "B", "C"]}, "No row with a unit id for the variants \\['C'\\]"),
])
def test_refused(kw, match):
    df = rows(id=[1, 2, 3], v=["A", "B", "B"])
    with pytest.raises(ValueError, match=match):
        check_units(df, **{"unit_col": "id", "variant_col": "v", **kw})
