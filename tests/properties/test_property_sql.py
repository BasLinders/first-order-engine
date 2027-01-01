"""
Properties of the foe.data SQL builders (roadmap C1.4, docs/dev/design/property-tests.md
sections 3 and 6): the same parameters give the same SQL, and every caller value travels as a
validated identifier or inside a string literal that closes where it should and decodes back
to the value; none reaches the query as code.

The builders are pure string functions and need no BigQuery client, so these tests run
without the bigquery extra.
"""

from datetime import date

from hypothesis import assume, given
from hypothesis import strategies as st
from pydantic import ValidationError

from foe.core.models import (
    BaselineExtractionParams,
    BinomialExtractionParams,
    BQConnectionConfig,
    DateRange,
    EventLogExtractionParams,
    ExperimentDefinition,
    MatchStrategy,
    TimeSeriesExtractionParams,
    TimeSeriesMetric,
    UserFilterType,
    VariantPair,
)
from foe.data.sql import event_log as event_log_sql
from foe.data.sql import experiments as ex
from foe.data.sql import ga4
from foe.data.sql import timeseries as ts_sql

CONN = BQConnectionConfig(project="my-proj", dataset="analytics_123")
RANGE = DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 1, 31))
MARK = "DROPME"

# Quotes, backslashes, comment and statement characters, line breaks, wildcards, spaces and
# non-ASCII characters; every value ends in a marker that must never appear as code.
hostile = st.text(alphabet=list("ab'\"\\`;-/*%_ \n\r\u00e9\u4e2d)("), min_size=1,
                  max_size=12).map(lambda s: s + MARK)


class UnclosedLiteral(AssertionError):
    pass


def _scan(sql):
    """(decoded string literals, the code with literals and comments removed), for GoogleSQL
    single-line quoted and raw literals, backtick identifiers and both comment forms."""
    literals, code, i, n = [], [], 0, len(sql)
    while i < n:
        c = sql[i]
        if sql.startswith("--", i) or c == "#":
            j = sql.find("\n", i)
            i = n if j < 0 else j
            continue
        if sql.startswith("/*", i):
            i = sql.index("*/", i + 2) + 2
            continue
        if c == "`":
            j = sql.index("`", i + 1)
            code.append(sql[i:j + 1])
            i = j + 1
            continue
        raw = c in "rR" and i + 1 < n and sql[i + 1] in "'\"" and \
            (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_"))
        if raw or c in "'\"":
            i += 1 if raw else 0
            quote = sql[i]
            assert not sql.startswith(quote * 3, i), "triple-quoted literal"
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise UnclosedLiteral(sql)
                ch = sql[i]
                if ch in "\n\r":
                    raise UnclosedLiteral(
                        f"line break inside a literal: {sql[max(0, i - 40):i]!r}")
                if ch == "\\":
                    nxt = sql[i + 1]
                    buf.append(
                        ch + nxt if raw else {"n": "\n", "r": "\r", "t": "\t"}.get(nxt, nxt))
                    i += 2
                    continue
                if ch == quote:
                    i += 1
                    break
                buf.append(ch)
                i += 1
            literals.append("".join(buf))
            code.append(" ")
            continue
        code.append(c)
        i += 1
    return literals, "".join(code)


def _assert_carried(sql, *values):
    literals, code = _scan(sql)
    assert MARK not in code, code
    for value in values:
        assert any(value in lit for lit in literals), (value, literals)


def _build(builder, model, **fields):
    try:
        params = model(**fields)
    except ValidationError:
        assume(False)
    first = builder(params)
    assert builder(model(**fields)) == first        # the same parameters, the same SQL
    return first


@given(kind=st.sampled_from(list(UserFilterType)), value=hostile, country=hostile)
def test_baseline_carries_filter_values_as_literals(kind, value, country):
    sql = _build(ex.build_baseline, BaselineExtractionParams, connection=CONN, date_range=RANGE,
                 filter_type=kind, filter_value=value, country_filter=country)
    _assert_carried(sql, value, country.strip().lower())


@given(kind=st.sampled_from(list(UserFilterType)), value=hostile,
       events=st.lists(hostile, min_size=1, max_size=3))
def test_event_log_carries_filter_values_and_event_names_as_literals(kind, value, events):
    sql = _build(event_log_sql.build_event_log, EventLogExtractionParams, connection=CONN,
                 date_range=RANGE, filter_type=kind, filter_value=value, event_names=events)
    _assert_carried(sql, value, *events)


@given(kind=st.sampled_from(list(UserFilterType)), value=hostile)
def test_timeseries_carries_filter_values_as_literals(kind, value):
    sql = _build(ts_sql.build_timeseries, TimeSeriesExtractionParams, connection=CONN,
                 date_range=RANGE, metrics=[
                     TimeSeriesMetric.VISITORS], filter_type=kind,
                 filter_value=value)
    _assert_carried(sql, value)


@given(a=hostile, b=hostile, prefix=hostile, strategy=st.sampled_from(list(MatchStrategy)))
def test_binomial_carries_experiment_strings_as_literals(a, b, prefix, strategy):
    assume(a != b)
    experiment = ExperimentDefinition(experiment_id="exp1", prefix=prefix, variants=[
        VariantPair(label="A", string=a), VariantPair(label="B", string=b)])
    sql = _build(ex.build_binomial, BinomialExtractionParams, connection=CONN, date_range=RANGE,
                 param_key="exp_variant_string", match_strategy=strategy,
                 experiments=[experiment])
    _assert_carried(sql, a, b)


@given(value=st.text(min_size=1, max_size=20))
def test_regex_literal_decodes_to_the_pattern(value):
    literals, code = _scan(f"SELECT REGEXP_CONTAINS(x, {ga4.regex_literal(value)})")
    assert literals == [value] and code == "SELECT REGEXP_CONTAINS(x,  )"


@given(value=st.text(min_size=1, max_size=20))
def test_identifier_validation_admits_only_safe_characters(value):
    try:
        ga4.validate_identifier(value)
    except ValueError:
        return
    assert all(ch.isascii() and (ch.isalnum() or ch in "_.") for ch in value), value
