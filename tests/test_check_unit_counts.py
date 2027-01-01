"""
``check_unit_counts()`` and the GA4 query that supplies its counts (roadmap item A8;
docs/dev/design/aa-checks.md, sections 4.1 and 4.2).
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from foe.analysis import check_unit_counts, check_units
from foe.core.models import (
    BQConnectionConfig,
    DateRange,
    DeviceFilter,
    ExperimentDefinition,
    MatchStrategy,
    UnitExtractionParams,
    UserFilterType,
    VariantPair,
    VariantsSeen,
)
from foe.data import DataEngine
from foe.data.sql import experiments as ex
from foe.schemas import from_json, to_json


@pytest.mark.parametrize("variants", [None, ["C", "A", "B"], ["B", "A"]])
def test_equals_the_check_on_rows(variants):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"id": rng.integers(0, 900, 2000),
                      "v": rng.choice(list("ABC"), 2000)})
    counts = df.groupby("id").v.agg(lambda g: tuple(sorted(set(g)))).value_counts()
    seen = [{"variants": list(k), "units": int(n)} for k, n in counts.items()]
    rows, r = check_units(
        df, "id", "v", variants=variants), check_unit_counts(seen, variants)
    for name in ("variants", "units", "seen", "cross_arm_units", "cross_arm_share", "risk_flags",
                 "conclusion"):
        assert getattr(r, name) == getattr(rows, name), name
    assert [(a.variant, a.units, a.cross_arm_units) for a in r.arms] == [
        (a.variant, a.units, a.cross_arm_units) for a in rows.arms]
    assert (r.rows, r.duplicate_units, r.blank_unit_rows, r.blank_outcomes) == (
        None, None, None, [])
    assert from_json("UnitCheck", to_json(r)) == r
    shuffled = check_unit_counts([{**s, "variants": s["variants"][::-1]} for s in seen[::-1]],
                                 variants)
    assert shuffled == r


def test_equal_combinations_are_added():
    r = check_unit_counts([
        VariantsSeen(variants=["A"], units=50), VariantsSeen(variants=["B"], units=40),
        VariantsSeen(variants=["A", "B"], units=3), VariantsSeen(
            variants=["B", "A"], units=2),
        VariantsSeen(variants=["A", "other"], units=5), VariantsSeen(
            variants=["other"], units=9),
    ], variants=["A", "B"])
    assert (r.units, r.cross_arm_units, r.arms[0].units) == (100, 5, 60)
    assert r.risk_flags == ["cross_arm_units"]
    assert r.conclusion == "5 of 100 units (5.00%) were seen in more than one variant."
    clean = check_unit_counts([{"variants": [v], "units": 10} for v in "AB"])
    assert clean.risk_flags == [] and clean.cross_arm_share == 0.0


@pytest.mark.parametrize("seen, variants, match", [
    ([{"variants": ["A"], "units": 5}], None, "2 to 50 variants"),
    ([{"variants": ["A"], "units": 5}], ["A", "B"], "No units for the variants \\['B'\\]"),
    ([{"variants": ["A", "B"], "units": 5}], ["A", "A"], "unique"),
    ([{"variants": ["A", "B"], "units": -1}], None, "greater than or equal"),
    ([{"variants": [], "units": 1}], None, "at least 1 item"),
])
def test_refused(seen, variants, match):
    with pytest.raises(ValueError, match=match):
        check_unit_counts(seen, variants)


# --------------------------------------------------------------------- #
#  The GA4 query
# --------------------------------------------------------------------- #

def params(**kw):
    return UnitExtractionParams(**{**dict(
        connection=BQConnectionConfig(project="p", dataset="d"),
        date_range=DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 1, 31)),
        param_key="exp_variant", match_strategy=MatchStrategy.EXACT,
        experiments=[ExperimentDefinition(experiment_id="e", prefix="EXP1", variants=[
            VariantPair(label="A", string="EXP1_it's"), VariantPair(label="B", string="EXP1_b")])],
    ), **kw})


def test_query():
    sql = ex.build_variants_seen(params())
    assert "string_value IN ('EXP1_it\\'s', 'EXP1_b')" in sql
    assert "params.key = 'exp_variant'" in sql and "FROM `p.d.events_*`" in sql
    assert "ARRAY_AGG(DISTINCT variant_label IGNORE NULLS ORDER BY variant_label)" in sql
    assert sql.count("events_*") == 1  # one scan
    assert "filtered_users" not in sql and "exposure_device" not in sql
    assert "LIKE '%EXP1%'" in ex.build_variants_seen(
        params(match_strategy=MatchStrategy.LIKE))


def test_query_filters():
    sql = ex.build_variants_seen(params(
        device_filter=DeviceFilter.MOBILE, country_filter="Belgium",
        filter_type=UserFilterType.EVENT, filter_value="sign_up"))
    assert "COUNTIF(rn = 1\n    AND exposure_device = 'mobile'" in sql
    assert "LOWER(exposure_country) = 'belgium'" in sql
    assert "INNER JOIN filtered_users USING (user_pseudo_id)" in sql


def test_extraction_feeds_the_check(monkeypatch):
    found = pd.DataFrame(
        {"variants": ['["A"]', '["B"]', '["A","B"]'], "units": [60, 50, 4]})
    engine = DataEngine.__new__(DataEngine)
    monkeypatch.setattr(engine, "run", lambda sql: found, raising=False)
    seen = engine.extract_variants_seen(params())
    assert seen[2] == VariantsSeen(variants=["A", "B"], units=4)
    assert check_unit_counts(seen).cross_arm_units == 4
