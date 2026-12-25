"""
tests/test_data_engine.py

Tests for foe.data.sql (pure SQL-string builders) and the extraction
Pydantic models in foe.core.models. foe/data/engine.py (DataEngine itself)
is intentionally not exercised here -- it is a thin wrapper around
google-cloud-bigquery/google-auth-oauthlib (an optional extra) and is
excluded from coverage for the same reason ForecastingEngine's Prophet
internals and the other I/O-adjacent modules are (see pyproject.toml).
These tests instead lock down the SQL each builder produces: no live or
mocked BigQuery client is needed since nothing here executes a query.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from foe.core.models import (
    BaselineExtractionParams,
    BaselineOutputShape,
    BaselineOutputType,
    BinomialExtractionParams,
    BQConnectionConfig,
    ContinuousExtractionParams,
    ContinuousQueryMode,
    DateRange,
    DeviceFilter,
    EventLogExtractionParams,
    ExperimentDefinition,
    InteractionExtractionParams,
    MatchStrategy,
    SequentialExtractionParams,
    TimeSeriesExtractionParams,
    TimeSeriesMetric,
    UserFilterType,
    VariantPair,
)
from foe.data.sql import event_log as event_log_sql
from foe.data.sql import experiments as ex
from foe.data.sql import ga4
from foe.data.sql import timeseries as ts_sql


# --------------------------------------------------------------------- #
#  Fixtures
# --------------------------------------------------------------------- #

CONN = BQConnectionConfig(project="my-proj", dataset="analytics_123")
RANGE = DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 1, 31))


def make_experiment(exp_id="exp1", prefix="EXP1", a="EXP1_control", b="EXP1_variant") -> ExperimentDefinition:
    return ExperimentDefinition(
        experiment_id=exp_id,
        prefix=prefix,
        variants=[VariantPair(label="A", string=a), VariantPair(label="B", string=b)],
    )


# --------------------------------------------------------------------- #
#  foe.data.sql.ga4 -- shared primitives
# --------------------------------------------------------------------- #


def test_table_ref_backtick_quotes_wildcard_table():
    assert ga4.table_ref("proj", "ds") == "`proj.ds.events_*`"


def test_suffix_filter_bare_and_aliased():
    bare = ga4.suffix_filter("2026-01-01", "2026-01-31")
    assert bare.startswith("_TABLE_SUFFIX BETWEEN")
    aliased = ga4.suffix_filter("2026-01-01", "2026-01-31", alias="e")
    assert aliased.startswith("e._TABLE_SUFFIX BETWEEN")


def test_escape_literal_escapes_quotes_and_backslashes():
    assert ga4.escape_literal("O'Brien") == "O\\'Brien"
    assert ga4.escape_literal("a\\b") == "a\\\\b"


def test_validate_identifier_accepts_dotted_field_and_rejects_injection():
    assert ga4.validate_identifier("device.category") == "device.category"
    with pytest.raises(ValueError, match="identifier"):
        ga4.validate_identifier("device.category; DROP TABLE x")


def test_validate_table_ref_allows_hyphenated_project_ids():
    assert ga4.validate_table_ref("my-project-123.ds.tbl") == "my-project-123.ds.tbl"
    with pytest.raises(ValueError):
        ga4.validate_table_ref("my project.ds.tbl")


def test_table_ref_rejects_backtick_in_project_or_dataset():
    # An unvalidated project/dataset would let a stray backtick break out of
    # the backtick-quoted table reference -- table_ref is the single
    # most-used builder in the package, so this is a direct injection
    # surface if left unchecked.
    with pytest.raises(ValueError):
        ga4.table_ref("proj`.evil.events_* --", "ds")
    with pytest.raises(ValueError):
        ga4.table_ref("proj", "ds`; DROP TABLE x")


def test_regex_literal_is_a_regular_literal_that_decodes_to_the_pattern():
    # The literal decodes \\ to \, so the regex engine still sees \d; the quote stays escaped.
    assert ga4.regex_literal("O'Brien") == "'O\\'Brien'"
    assert ga4.regex_literal(r"\d+") == r"'\\d+'"
    # A backslash before a quote closed a raw literal r'...' early (C1.4).
    assert ga4.regex_literal("a\\') OR TRUE --") == r"'a\\\') OR TRUE --'"


# --------------------------------------------------------------------- #
#  BaselineExtractionParams / build_baseline
# --------------------------------------------------------------------- #


def test_baseline_per_user_requires_revenue_output_type():
    with pytest.raises(ValidationError, match="per_user"):
        BaselineExtractionParams(
            connection=CONN,
            date_range=RANGE,
            output_type=BaselineOutputType.BINOMIAL,
            output_shape=BaselineOutputShape.PER_USER,
        )


@pytest.mark.parametrize(
    "output_shape,output_type",
    [
        (BaselineOutputShape.AGGREGATE, BaselineOutputType.BINOMIAL),
        (BaselineOutputShape.AGGREGATE, BaselineOutputType.REVENUE),
        (BaselineOutputShape.DAILY, BaselineOutputType.BINOMIAL),
        (BaselineOutputShape.DAILY, BaselineOutputType.REVENUE),
        (BaselineOutputShape.PER_USER, BaselineOutputType.REVENUE),
    ],
)
def test_build_baseline_every_shape_and_type_produces_valid_sql_skeleton(output_shape, output_type):
    params = BaselineExtractionParams(
        connection=CONN, date_range=RANGE, output_shape=output_shape, output_type=output_type
    )
    sql = ex.build_baseline(params)
    assert "`my-proj.analytics_123.events_*`" in sql
    assert "2026-01-01" in sql and "2026-01-31" in sql
    assert sql.rstrip().endswith(";")


def test_build_baseline_with_contains_filter_adds_page_view_cte():
    params = BaselineExtractionParams(
        connection=CONN,
        date_range=RANGE,
        filter_type=UserFilterType.CONTAINS,
        filter_value="checkout",
    )
    sql = ex.build_baseline(params)
    assert "filtered_users AS" in sql
    assert "page_view" in sql
    assert "checkout" in sql


def test_build_baseline_with_event_filter_scopes_to_named_event():
    params = BaselineExtractionParams(
        connection=CONN, date_range=RANGE, filter_type=UserFilterType.EVENT, filter_value="add_to_cart"
    )
    sql = ex.build_baseline(params)
    assert "event_name = 'add_to_cart'" in sql


def test_build_baseline_limit_appended():
    params = BaselineExtractionParams(connection=CONN, date_range=RANGE)
    sql = ex.build_baseline(params, limit=10)
    assert "LIMIT 10" in sql


def test_build_baseline_escapes_quote_in_filter_value():
    params = BaselineExtractionParams(
        connection=CONN, date_range=RANGE, filter_type=UserFilterType.EVENT, filter_value="o'brien"
    )
    sql = ex.build_baseline(params)
    assert "event_name = 'o\\'brien'" in sql


def test_build_baseline_regex_filter_escapes_quote_without_touching_backslashes():
    # A quote in a REGEX filter_value must not be able to close the literal
    # early; the backslash in \d is doubled, which the literal decodes back,
    # so the regex still means "one or more digits".
    params = BaselineExtractionParams(
        connection=CONN, date_range=RANGE, filter_type=UserFilterType.REGEX, filter_value=r"o'brien\d+"
    )
    sql = ex.build_baseline(params)
    assert r"REGEXP_CONTAINS(params.value.string_value, 'o\'brien\\d+')" in sql


# --------------------------------------------------------------------- #
#  BinomialExtractionParams / build_binomial
# --------------------------------------------------------------------- #


def test_build_binomial_includes_requested_kpi_ctes_only():
    params = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="exp_variant_string",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
        kpi_login=True,
        kpi_ideal=True,
        kpi_create_account=False,
    )
    sql = ex.build_binomial(params)
    assert "login_data AS" in sql
    assert "ideal_users AS" in sql
    assert "create_account_data AS" not in sql
    assert "EXP1_control" in sql and "EXP1_variant" in sql


def test_build_binomial_like_strategy_uses_prefix_and_like_operator():
    params = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="exp_variant_string",
        match_strategy=MatchStrategy.LIKE,
        experiments=[make_experiment(prefix="EXP1")],
    )
    sql = ex.build_binomial(params)
    assert "LIKE '%EXP1%'" in sql
    assert "exp_variant_string LIKE '%EXP1_control%'" in sql


def test_binomial_experiments_rejects_more_than_one():
    # build_binomial only ever reads experiments[0] -- a second entry would
    # silently be dropped rather than processed, so the model caps the list
    # at 1 instead of accepting and quietly ignoring extras.
    with pytest.raises(ValidationError):
        BinomialExtractionParams(
            connection=CONN,
            date_range=RANGE,
            param_key="k",
            match_strategy=MatchStrategy.EXACT,
            experiments=[make_experiment(exp_id="exp1"), make_experiment(
                exp_id="exp2", prefix="EXP2")],
        )


def test_build_binomial_without_post_exposure_filter_omits_timestamp_gate():
    params = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="exp_variant_string",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
        post_exposure_filter=False,
    )
    sql = ex.build_binomial(params)
    assert "first_exposure_timestamp" not in sql


# --------------------------------------------------------------------- #
#  ContinuousExtractionParams / build_continuous
# --------------------------------------------------------------------- #


def test_build_continuous_device_filter_and_query_mode():
    params = ContinuousExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="exp_variant_string",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
        device_filter=DeviceFilter.MOBILE,
        query_mode=ContinuousQueryMode.REVENUE_ONLY,
    )
    sql = ex.build_continuous(params)
    assert "device_filter STRING DEFAULT 'mobile'" in sql
    assert "INNER JOIN ecommerce_data" in sql


def test_build_continuous_all_users_mode_left_joins_ecommerce():
    params = ContinuousExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="exp_variant_string",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
        query_mode=ContinuousQueryMode.ALL_USERS,
    )
    sql = ex.build_continuous(params)
    assert "LEFT JOIN ecommerce_data" in sql


@pytest.mark.parametrize("builder,params_cls,join", [
    (ex.build_binomial, BinomialExtractionParams,
     "INNER JOIN filtered_users fu ON vd.variant_user_pseudo_id = fu.user_pseudo_id"),
    (ex.build_continuous, ContinuousExtractionParams,
     "INNER JOIN filtered_users fu ON vd.user_pseudo_id = fu.user_pseudo_id"),
])
@pytest.mark.parametrize("filter_type,condition", [
    (UserFilterType.CONTAINS, "params.value.string_value LIKE '%/checkout%'"),
    (UserFilterType.REGEX, "REGEXP_CONTAINS(params.value.string_value, '/checkout')"),
    (UserFilterType.EVENT, "AND event_name = '/checkout'"),
])
def test_raw_table_builders_apply_the_user_filter(
    builder, params_cls, join, filter_type, condition
):
    # Like their *_from_shared_scan counterparts, the raw-table builders must
    # scope to the filtered users rather than silently ignore the filter.
    params = params_cls(
        connection=CONN, date_range=RANGE, param_key="k",
        match_strategy=MatchStrategy.EXACT, experiments=[make_experiment()],
        filter_type=filter_type, filter_value="/checkout",
    )
    sql = builder(params)
    assert "filtered_users AS (" in sql
    assert condition in sql
    assert join in sql


@pytest.mark.parametrize("builder,params_cls", [
    (ex.build_binomial, BinomialExtractionParams),
    (ex.build_continuous, ContinuousExtractionParams),
])
def test_raw_table_builders_without_filter_have_no_filter_cte(builder, params_cls):
    params = params_cls(
        connection=CONN, date_range=RANGE, param_key="k",
        match_strategy=MatchStrategy.EXACT, experiments=[make_experiment()],
    )
    assert "filtered_users" not in builder(params)


def test_continuous_like_strategy_wraps_variant_strings_in_wildcards():
    # Without % the LIKE was an exact match, unlike every other builder.
    params = ContinuousExtractionParams(
        connection=CONN, date_range=RANGE, param_key="k",
        match_strategy=MatchStrategy.LIKE, experiments=[make_experiment()],
    )
    for sql in (ex.build_continuous(params),
                ex.build_continuous_from_shared_scan(params)):
        assert "exp_variant_string LIKE '%EXP1_control%'" in sql
        assert "exp_variant_string LIKE 'EXP1_control'" not in sql


# --------------------------------------------------------------------- #
#  Shared scan
# --------------------------------------------------------------------- #


def test_experiment_shared_scan_flags_reflect_cost_warning_kpis_and_filters():
    binomial = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
        kpi_login=True,
        kpi_ideal=True,
    )
    need_page_location, need_payment_type = ex.experiment_shared_scan_flags(
        binomial, None)
    assert need_page_location is True
    assert need_payment_type is True

    plain_binomial = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
        kpi_login=False,
        kpi_ideal=False,
    )
    need_page_location, need_payment_type = ex.experiment_shared_scan_flags(
        plain_binomial, None)
    assert need_page_location is False
    assert need_payment_type is False


def test_build_binomial_from_shared_scan_has_no_leading_with_or_trailing_semicolon():
    params = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
    )
    cte_chain = ex.build_binomial_from_shared_scan(params)
    assert not cte_chain.lstrip().upper().startswith("WITH")
    assert not cte_chain.rstrip().endswith(";")


def test_shared_scan_single_output_wrapper_is_valid_sql_skeleton():
    binomial = BinomialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
    )
    shared_select = ex.build_shared_scan_select(
        CONN.project, CONN.dataset, "2026-01-01", "2026-01-31", "k")
    cte_chain = ex.build_binomial_from_shared_scan(binomial)
    sql = ex.build_experiment_single_output_sql(shared_select, cte_chain)
    assert sql.strip().startswith("--")
    assert "WITH shared_scan AS (" in sql
    assert sql.rstrip().endswith(";")


# --------------------------------------------------------------------- #
#  SequentialExtractionParams / build_sequential
# --------------------------------------------------------------------- #


def test_build_sequential_uses_custom_cumulative_table_when_given():
    params = SequentialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        experiments=[make_experiment()],
        cumulative_table="my-proj.ds.cumulative",
    )
    sql = ex.build_sequential(params)
    assert "`my-proj.ds.cumulative`" in sql
    assert "`project.dataset.cumulative_test_data`" not in sql


def test_build_sequential_defaults_cumulative_table_when_omitted():
    params = SequentialExtractionParams(
        connection=CONN, date_range=RANGE, param_key="k", experiments=[make_experiment()]
    )
    sql = ex.build_sequential(params)
    assert "`project.dataset.cumulative_test_data`" in sql


def test_build_sequential_rejects_unsafe_cumulative_table():
    params = SequentialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        experiments=[make_experiment()],
        cumulative_table="my proj`; DROP TABLE x --",
    )
    with pytest.raises(ValueError):
        ex.build_sequential(params)


def test_build_sequential_persistence_flags_declared_as_bool_literals():
    params = SequentialExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        experiments=[make_experiment()],
        use_persistence=False,
        reset_cumulative_data=True,
    )
    sql = ex.build_sequential(params)
    assert "DEFAULT FALSE" in sql
    assert "DEFAULT TRUE" in sql


# --------------------------------------------------------------------- #
#  InteractionExtractionParams / build_interaction
# --------------------------------------------------------------------- #


def test_interaction_requires_at_least_two_experiments():
    with pytest.raises(ValidationError):
        InteractionExtractionParams(
            connection=CONN, date_range=RANGE, param_key="k", experiments=[make_experiment()]
        )


def test_interaction_rejects_experiment_without_a_and_b_labels():
    # Without an 'A'/'B'-labeled variant, build_interaction's CASE WHEN
    # silently classifies every one of that experiment's users as '' and
    # the final WHERE clause drops them all -- no error, just an empty
    # result. The model now catches this at construction time instead.
    mislabeled = ExperimentDefinition(
        experiment_id="exp1",
        prefix="EXP1",
        variants=[VariantPair(label="Control", string="EXP1_control"), VariantPair(
            label="Treatment", string="EXP1_variant")],
    )
    with pytest.raises(ValidationError, match="labeled 'A' and 'B'"):
        InteractionExtractionParams(
            connection=CONN, date_range=RANGE, param_key="k", experiments=[mislabeled, make_experiment(exp_id="exp2")]
        )


def test_build_interaction_two_experiments_builds_concat_classification():
    exp1 = make_experiment(exp_id="exp1", a="EXP1_A", b="EXP1_B")
    exp2 = make_experiment(exp_id="exp2", a="EXP2_A", b="EXP2_B")
    params = InteractionExtractionParams(
        connection=CONN, date_range=RANGE, param_key="k", experiments=[exp1, exp2])
    sql = ex.build_interaction(params)
    assert "CONCAT(" in sql
    assert "EXP1_A" in sql and "EXP2_A" in sql


# --------------------------------------------------------------------- #
#  Auto-detect queries
# --------------------------------------------------------------------- #


def test_autodetect_variants_query_scopes_to_param_key_and_prefix():
    sql = ex.build_autodetect_variants_query(
        CONN.project, CONN.dataset, "2026-01-01", "2026-01-02", "k", "EXP1")
    assert "params.key = 'k'" in sql
    assert "LIKE '%EXP1%'" in sql


def test_autodetect_event_names_query_orders_by_frequency():
    sql = ex.build_autodetect_event_names_query(
        CONN.project, CONN.dataset, "2026-01-01", "2026-01-02", limit=50)
    assert "ORDER BY event_count DESC" in sql
    assert "LIMIT 50" in sql


# --------------------------------------------------------------------- #
#  EventLogExtractionParams / build_event_log (process mining)
# --------------------------------------------------------------------- #


def test_build_event_log_default_shape_is_user_and_event_name():
    params = EventLogExtractionParams(connection=CONN, date_range=RANGE)
    sql = event_log_sql.build_event_log(params)
    assert "user_pseudo_id AS case_id" in sql
    assert "event_name AS activity" in sql
    assert "TIMESTAMP_MICROS(event_timestamp) AS timestamp" in sql


def test_build_event_log_restricts_to_requested_event_names():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, event_names=["page_view", "purchase"])
    sql = event_log_sql.build_event_log(params)
    # event_filter is applied against the raw activity_col ('event_name'),
    # not the 'activity' alias assigned in the outer SELECT.
    assert "event_name IN ('page_view', 'purchase')" in sql


def test_build_event_log_adds_attribute_columns():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, attribute_params=[
            "page_location", "page_title"]
    )
    sql = event_log_sql.build_event_log(params)
    assert "AS page_location" in sql
    assert "AS page_title" in sql


def test_build_event_log_dedupes_exact_duplicate_attribute_key():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, attribute_params=[
            "page_location", "page_location"]
    )
    sql = event_log_sql.build_event_log(params)
    assert sql.count("AS page_location") == 1


def test_build_event_log_rejects_colliding_distinct_attribute_keys():
    # 'page.location' and 'page_location' both sanitize to the same column
    # alias -- silently keeping only the first would drop a column the
    # caller explicitly asked for with no indication why.
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, attribute_params=[
            "page.location", "page_location"]
    )
    with pytest.raises(ValueError, match="disambiguate"):
        event_log_sql.build_event_log(params)


def test_build_event_log_event_filter_scopes_cases_not_rows():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, filter_type=UserFilterType.EVENT, filter_value="purchase"
    )
    sql = event_log_sql.build_event_log(params)
    assert "filtered_cases AS" in sql
    assert "INNER JOIN filtered_cases fc ON base.case_id = fc.case_id" in sql


def test_build_event_log_contains_filter_matches_page_location():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, filter_type=UserFilterType.CONTAINS, filter_value="/checkout"
    )
    sql = event_log_sql.build_event_log(params)
    assert "params.value.string_value LIKE '%/checkout%'" in sql
    assert "params.key = 'page_location'" in sql


def test_build_event_log_regex_filter_matches_page_location():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, filter_type=UserFilterType.REGEX, filter_value=r"/product/\d+"
    )
    sql = event_log_sql.build_event_log(params)
    assert r"REGEXP_CONTAINS(params.value.string_value, '/product/\\d+')" in sql


def test_build_event_log_custom_case_and_activity_columns():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, case_id_col="ga_session_id", activity_col="event_name"
    )
    sql = event_log_sql.build_event_log(params)
    assert "ga_session_id AS case_id" in sql


def test_build_event_log_rejects_unsafe_case_id_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, case_id_col="user_id; DROP TABLE x")
    with pytest.raises(ValueError):
        event_log_sql.build_event_log(params)


def test_build_event_log_always_emits_user_id_by_default():
    params = EventLogExtractionParams(connection=CONN, date_range=RANGE)
    sql = event_log_sql.build_event_log(params)
    assert "user_pseudo_id AS user_id" in sql


def test_build_event_log_include_user_id_false_omits_the_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_user_id=False)
    sql = event_log_sql.build_event_log(params)
    assert "AS user_id" not in sql


def test_build_event_log_session_id_param_gives_session_level_case_id():
    # ga_session_id isn't a flat column -- it must come from the nested
    # event_params array, not a plain `{col} AS case_id` reference.
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, session_id_param="ga_session_id"
    )
    sql = event_log_sql.build_event_log(params)
    assert "user_pseudo_id AS case_id" not in sql
    assert "WHERE ep.key = 'ga_session_id'" in sql
    assert "ep.value.int_value" in sql
    assert "AS case_id" in sql
    # user_id is still emitted separately, so a caller can build a
    # composite (user_id + session) key downstream, the way process-mining tools do.
    assert "user_pseudo_id AS user_id" in sql


def test_build_event_log_session_id_param_and_custom_case_id_col_conflict():
    with pytest.raises(ValidationError, match="mutually exclusive"):
        EventLogExtractionParams(
            connection=CONN, date_range=RANGE, session_id_param="ga_session_id", case_id_col="client_id"
        )


def test_build_event_log_session_id_param_still_used_in_case_filter_cte():
    params = EventLogExtractionParams(
        connection=CONN,
        date_range=RANGE,
        session_id_param="ga_session_id",
        filter_type=UserFilterType.EVENT,
        filter_value="purchase",
    )
    sql = event_log_sql.build_event_log(params)
    assert "filtered_cases AS" in sql
    # the filtered_cases CTE must key off the same session-level expression,
    # not silently fall back to a flat user_pseudo_id reference.
    assert "WHERE ep.key = 'ga_session_id'" in sql.split("filtered_cases AS")[
                                                         1].split("base AS")[0]


def test_build_event_log_include_purchase_revenue_adds_typed_revenue_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_purchase_revenue=True)
    sql = event_log_sql.build_event_log(params)
    assert "ecommerce.purchase_revenue AS revenue" in sql


def test_build_event_log_numeric_attribute_params_coalesces_typed_value_slots():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, numeric_attribute_params=[
            "value", "engagement_time_msec"]
    )
    sql = event_log_sql.build_event_log(params)
    assert "COALESCE(ep.value.double_value, ep.value.float_value, CAST(ep.value.int_value AS FLOAT64))" in sql
    assert "WHERE ep.key = 'value'" in sql
    assert "AS value" in sql
    assert "AS engagement_time_msec" in sql
    # numeric params must not go through the string_value-only reader.
    assert "ep.value.string_value FROM UNNEST(event_params) AS ep WHERE ep.key = 'value'" not in sql


def test_build_event_log_rejects_same_key_as_both_string_and_numeric():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, attribute_params=["value"], numeric_attribute_params=["value"]
    )
    with pytest.raises(ValueError, match="disambiguate"):
        event_log_sql.build_event_log(params)


def test_build_event_log_string_and_numeric_attribute_params_coexist():
    params = EventLogExtractionParams(
        connection=CONN,
        date_range=RANGE,
        attribute_params=["page_location"],
        numeric_attribute_params=["value"],
    )
    sql = event_log_sql.build_event_log(params)
    assert "AS page_location" in sql
    assert "AS value" in sql


def test_build_event_log_purchase_revenue_requires_purchase_in_restricted_event_names():
    # GA4 only ever populates ecommerce.purchase_revenue on 'purchase' events -- if it's
    # filtered out of event_names, revenue would come back NULL for every row, which reads as
    # "the column is broken" rather than "the event that carries it wasn't requested".
    with pytest.raises(ValidationError, match="doesn't include 'purchase'"):
        EventLogExtractionParams(
            connection=CONN,
            date_range=RANGE,
            include_purchase_revenue=True,
            event_names=["page_view", "add_to_cart"],
        )


def test_build_event_log_purchase_revenue_allows_unrestricted_event_names():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_purchase_revenue=True)
    sql = event_log_sql.build_event_log(params)
    assert "ecommerce.purchase_revenue AS revenue" in sql


def test_build_event_log_purchase_revenue_allows_purchase_in_event_names():
    params = EventLogExtractionParams(
        connection=CONN,
        date_range=RANGE,
        include_purchase_revenue=True,
        event_names=["purchase", "page_view"],
    )
    sql = event_log_sql.build_event_log(params)
    assert "ecommerce.purchase_revenue AS revenue" in sql


def test_build_event_log_include_device_adds_device_category_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_device=True)
    sql = event_log_sql.build_event_log(params)
    assert "device.category AS device_category" in sql


def test_build_event_log_include_device_false_omits_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_device=False)
    sql = event_log_sql.build_event_log(params)
    assert "device_category" not in sql


def test_build_event_log_include_traffic_source_prefers_session_last_click_with_fallback():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_traffic_source=True)
    sql = event_log_sql.build_event_log(params)
    assert (
        "COALESCE(session_traffic_source_last_click.manual_campaign.source, traffic_source.source) "
        "AS traffic_source" in sql
    )
    assert (
        "COALESCE(session_traffic_source_last_click.manual_campaign.medium, traffic_source.medium) "
        "AS traffic_medium" in sql
    )


def test_build_event_log_include_traffic_source_false_omits_columns():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_traffic_source=False)
    sql = event_log_sql.build_event_log(params)
    assert "traffic_source" not in sql
    assert "traffic_medium" not in sql


def test_build_event_log_include_item_category_matches_prox_static_sql_expression():
    # A downstream tool's static SQL template (CSV-export users) uses this exact expression --
    # matching it keeps both of that tool's GA4 data paths consistent.
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_item_category=True)
    sql = event_log_sql.build_event_log(params)
    assert "(SELECT item_category FROM UNNEST(items) LIMIT 1) AS category" in sql


def test_build_event_log_include_item_category_false_omits_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_item_category=False)
    sql = event_log_sql.build_event_log(params)
    assert "item_category" not in sql


def test_build_event_log_include_geo_adds_geo_country_column():
    # geo.country is populated by GA4's own IP geolocation -- no ecommerce/GTM implementation
    # required, unlike item_category, so it's a reliable segment dimension when category isn't.
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_geo=True)
    sql = event_log_sql.build_event_log(params)
    assert "geo.country AS geo_country" in sql


def test_build_event_log_include_geo_false_omits_column():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_geo=False)
    sql = event_log_sql.build_event_log(params)
    assert "geo_country" not in sql


def test_build_event_log_segment_flags_coexist_with_revenue_and_attributes():
    params = EventLogExtractionParams(
        connection=CONN,
        date_range=RANGE,
        include_purchase_revenue=True,
        include_device=True,
        include_traffic_source=True,
        include_item_category=True,
        include_geo=True,
        attribute_params=["page_location"],
    )
    sql = event_log_sql.build_event_log(params)
    assert "ecommerce.purchase_revenue AS revenue" in sql
    assert "device.category AS device_category" in sql
    assert "AS traffic_source" in sql
    assert "AS category" in sql
    assert "geo.country AS geo_country" in sql
    assert "AS page_location" in sql


# --------------------------------------------------------------------- #
#  build_event_log_preview (cheap column-sample query)
# --------------------------------------------------------------------- #


def test_build_event_log_preview_caps_rows_and_narrows_date_window():
    params = EventLogExtractionParams(
        connection=CONN, date_range=RANGE, include_device=True)
    sql = event_log_sql.build_event_log_preview(params, sample_rows=20, sample_days=1)
    assert "LIMIT 20" in sql
    assert "device.category AS device_category" in sql
    # RANGE spans 2026-01-01..2026-01-31; a 1-day sample window should scope to end_date only.
    assert "PARSE_DATE('%Y-%m-%d', '2026-01-31')" in sql
    assert sql.count("PARSE_DATE('%Y-%m-%d', '2026-01-01')") == 0


def test_build_event_log_preview_hard_caps_sample_rows_regardless_of_caller_input():
    params = EventLogExtractionParams(connection=CONN, date_range=RANGE)
    sql = event_log_sql.build_event_log_preview(params, sample_rows=10_000)
    assert "LIMIT 50" in sql
    assert "LIMIT 10000" not in sql


def test_build_event_log_preview_window_never_precedes_original_start_date():
    narrow_range = DateRange(start_date=date(2026, 1, 30), end_date=date(2026, 1, 31))
    params = EventLogExtractionParams(connection=CONN, date_range=narrow_range)
    sql = event_log_sql.build_event_log_preview(params, sample_days=5)
    assert "PARSE_DATE('%Y-%m-%d', '2026-01-30')" in sql
    assert "PARSE_DATE('%Y-%m-%d', '2026-01-29')" not in sql


# --------------------------------------------------------------------- #
#  TimeSeriesExtractionParams / build_timeseries (forecasting input)
# --------------------------------------------------------------------- #


def test_timeseries_event_count_requires_custom_event_name():
    with pytest.raises(ValidationError, match="custom_event_name"):
        TimeSeriesExtractionParams(
            connection=CONN, date_range=RANGE, metrics=[TimeSeriesMetric.EVENT_COUNT]
        )


def test_build_timeseries_default_metrics_shape_matches_forecasting_engine_contract():
    params = TimeSeriesExtractionParams(
        connection=CONN,
        date_range=RANGE,
        metrics=[TimeSeriesMetric.VISITORS,
            TimeSeriesMetric.CONVERSIONS, TimeSeriesMetric.REVENUE],
    )
    sql = ts_sql.build_timeseries(params)
    assert "AS date" in sql
    assert "AS visitors" in sql
    assert "AS conversions" in sql
    assert "AS revenue" in sql
    assert "GROUP BY date" in sql
    assert "segment" not in sql


def test_build_timeseries_segment_col_groups_by_segment_too():
    params = TimeSeriesExtractionParams(
        connection=CONN,
        date_range=RANGE,
        metrics=[TimeSeriesMetric.VISITORS],
        segment_col="device.category",
    )
    sql = ts_sql.build_timeseries(params)
    assert "main.device.category AS segment" in sql
    assert "GROUP BY date, segment" in sql


def test_build_timeseries_custom_conversion_event():
    params = TimeSeriesExtractionParams(
        connection=CONN,
        date_range=RANGE,
        metrics=[TimeSeriesMetric.CONVERSIONS],
        conversion_event="sign_up",
    )
    sql = ts_sql.build_timeseries(params)
    assert "event_name = 'sign_up'" in sql


def test_build_timeseries_event_count_metric():
    params = TimeSeriesExtractionParams(
        connection=CONN,
        date_range=RANGE,
        metrics=[TimeSeriesMetric.EVENT_COUNT],
        custom_event_name="add_to_cart",
    )
    sql = ts_sql.build_timeseries(params)
    assert "event_name = 'add_to_cart'" in sql
    assert "AS custom_event_count" in sql


def test_build_timeseries_rejects_unsafe_segment_col():
    params = TimeSeriesExtractionParams(
        connection=CONN,
        date_range=RANGE,
        metrics=[TimeSeriesMetric.VISITORS],
        segment_col="device.category; DROP TABLE x",
    )
    with pytest.raises(ValueError):
        ts_sql.build_timeseries(params)


# --------------------------------------------------------------------- #
#  DateRange validation
# --------------------------------------------------------------------- #


def test_date_range_rejects_start_after_end():
    with pytest.raises(ValidationError, match="start_date"):
        DateRange(start_date=date(2026, 2, 1), end_date=date(2026, 1, 1))


# --------------------------------------------------------------------- #
#  Device / country filters (every builder, 'all' by default)
# --------------------------------------------------------------------- #


def test_segment_conditions_all_is_no_filter_in_any_case():
    assert ga4.segment_conditions("all", "all") == []
    assert ga4.segment_conditions("ALL", " All ") == []
    assert ga4.segment_conditions("all", "") == []


def test_segment_conditions_country_is_case_insensitive_and_escaped():
    conds = ga4.segment_conditions("mobile", "Côte d'Ivoire")
    assert conds == [
        "device.category = 'mobile'",
        "LOWER(geo.country) = 'côte d\\'ivoire'",
    ]


def _exp_kwargs():
    return dict(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        match_strategy=MatchStrategy.EXACT,
        experiments=[make_experiment()],
    )


def _all_builders(**filters):
    """(name, sql) for every builder, built with the given filter kwargs."""
    shared_select = ex.build_shared_scan_select(
        CONN.project, CONN.dataset, "2026-01-01", "2026-01-31", "k", need_geo_country=True
    )
    binomial = BinomialExtractionParams(**_exp_kwargs(), **filters)
    continuous = ContinuousExtractionParams(**_exp_kwargs(), **filters)
    seq_kwargs = {k: v for k, v in _exp_kwargs().items() if k != "match_strategy"}
    return [
        ("baseline", ex.build_baseline(BaselineExtractionParams(
            connection=CONN, date_range=RANGE, **filters))),
        ("binomial", ex.build_binomial(binomial)),
        ("continuous", ex.build_continuous(continuous)),
        ("binomial_shared", ex.build_experiment_single_output_sql(
            shared_select, ex.build_binomial_from_shared_scan(binomial))),
        ("continuous_shared", ex.build_experiment_single_output_sql(
            shared_select, ex.build_continuous_from_shared_scan(continuous))),
        ("sequential", ex.build_sequential(SequentialExtractionParams(**seq_kwargs, **filters))),
        (
            "interaction",
            ex.build_interaction(
                InteractionExtractionParams(
                    connection=CONN,
                    date_range=RANGE,
                    param_key="k",
                    experiments=[make_experiment(), make_experiment(
                        "exp2", "EXP2", "EXP2_a", "EXP2_b")],
                    **filters,
                )
            ),
        ),
        ("event_log", event_log_sql.build_event_log(
            EventLogExtractionParams(connection=CONN, date_range=RANGE, **filters))),
        (
            "timeseries",
            ts_sql.build_timeseries(
                TimeSeriesExtractionParams(
                    connection=CONN, date_range=RANGE, metrics=[TimeSeriesMetric.VISITORS], **filters
                )
            ),
        ),
    ]


def test_filters_default_to_all_on_every_params_model():
    for model in (
        BaselineExtractionParams(connection=CONN, date_range=RANGE),
        BinomialExtractionParams(**_exp_kwargs()),
        ContinuousExtractionParams(**_exp_kwargs()),
        EventLogExtractionParams(connection=CONN, date_range=RANGE),
        TimeSeriesExtractionParams(connection=CONN, date_range=RANGE, metrics=[
                                   TimeSeriesMetric.VISITORS]),
    ):
        assert model.device_filter == DeviceFilter.ALL
        assert model.country_filter == "all"


def test_default_filters_add_no_conditions_to_any_builder():
    for name, sql in _all_builders():
        assert "LOWER(" not in sql, name
        assert "exposure_device" not in sql, name
        assert "exposure_country" not in sql, name
        assert "AS first_exposure\n" not in sql, name
        assert "first_exposure." not in sql, name


def test_country_filter_applies_in_every_builder():
    for name, sql in _all_builders(country_filter="Netherlands"):
        assert "= 'netherlands'" in sql, name


def test_device_filter_applies_in_every_builder():
    for name, sql in _all_builders(device_filter=DeviceFilter.MOBILE):
        assert "'mobile'" in sql, name


def test_event_level_builders_filter_rows_directly():
    built = dict(_all_builders(
        device_filter=DeviceFilter.DESKTOP, country_filter="Belgium"))
    assert "AND main.device.category = 'desktop'\n  AND LOWER(main.geo.country) = 'belgium'" in built[
                                                              "baseline"]
    assert "AND main.device.category = 'desktop'" in built["timeseries"]
    assert "AND device.category = 'desktop'\n    AND LOWER(geo.country) = 'belgium'" in built[
                                                           "event_log"]


def test_experiment_builders_filter_on_first_exposure_not_kpi_events():
    built = dict(_all_builders(
        device_filter=DeviceFilter.MOBILE, country_filter="Germany"))
    for name in ("binomial", "binomial_shared", "sequential"):
        sql = built[name]
        assert "WHERE rn = 1\n    AND exposure_device = 'mobile'\n    AND LOWER(exposure_country) = 'germany'" in sql, name
        # KPI CTEs stay unfiltered -- a conversion on another device still counts.
        assert sql.count("'mobile'") == sql.count("exposure_device = 'mobile'") + sql.count(
            "device.category = 'mobile'  THEN"
        ) + sql.count("device_category = 'mobile'  THEN"), name
    interaction = built["interaction"]
    assert "ORDER BY event_timestamp LIMIT 1)[OFFSET(0)] AS first_exposure" in interaction
    assert "WHERE first_exposure.device_category = 'mobile'" in interaction


def test_continuous_keeps_primary_device_rule_and_adds_country_on_exposure():
    built = dict(_all_builders(
        device_filter=DeviceFilter.MOBILE, country_filter="Germany"))
    for name in ("continuous", "continuous_shared"):
        sql = built[name]
        assert "dd.primary_device = 'mobile'" in sql, name
        assert "exposure_device" not in sql, name
        assert "WHERE rn = 1\n    AND LOWER(exposure_country) = 'germany'" in sql, name
    assert "geo.country AS geo_country" in built["continuous"]


def test_shared_scan_projects_geo_country_only_when_a_country_filter_needs_it():
    plain = BinomialExtractionParams(**_exp_kwargs())
    with_country = ContinuousExtractionParams(**_exp_kwargs(), country_filter="France")
    assert ex.experiment_shared_scan_needs_geo_country(plain, None) is False
    assert ex.experiment_shared_scan_needs_geo_country(plain, with_country) is True
    select = ex.build_shared_scan_select(
        CONN.project, CONN.dataset, "2026-01-01", "2026-01-31", "k")
    assert "geo_country" not in select


# --------------------------------------------------------------------- #
#  KPI mapping (custom_kpis) and revenue source
# --------------------------------------------------------------------- #

from foe.core.models import KpiEvent, RevenueSource  # noqa: E402

SIGNUP = KpiEvent(name="signups", event_name="sign_up")
PRICING = KpiEvent(name="pricing_views", event_name="page_view",
                   param_key="page_location", param_value="/pricing")


def test_kpi_event_validation():
    with pytest.raises(ValidationError, match="together"):
        KpiEvent(name="x", event_name="page_view", param_key="page_location")
    with pytest.raises(ValidationError):
        KpiEvent(name="bad name", event_name="sign_up")
    with pytest.raises(ValidationError, match="case-insensitive"):
        BinomialExtractionParams(
            **_exp_kwargs(), custom_kpis=[SIGNUP, KpiEvent(name="Signups", event_name="x")])
    assert SIGNUP.column == "kpi_signups"


def test_kpi_event_exact_match():
    k = KpiEvent(name="plan", event_name="select_plan", param_key="plan",
                 param_value="pro", param_match="exact")
    sql = ts_sql.build_timeseries(
        TimeSeriesExtractionParams(connection=CONN, date_range=RANGE, metrics=[
                                   TimeSeriesMetric.VISITORS], custom_kpis=[k])
    )
    assert "kp.key = 'plan' AND kp.value.string_value = 'pro'" in sql


def test_binomial_custom_kpis_raw_and_shared():
    p = BinomialExtractionParams(**_exp_kwargs(), custom_kpis=[SIGNUP, PRICING])
    raw = ex.build_binomial(p)
    assert "kpi_signups_users AS (" in raw
    assert "e.event_name = 'sign_up'" in raw
    assert "kp.key = 'page_location' AND kp.value.string_value LIKE '%/pricing%'" in raw
    assert "e.event_timestamp >= vd.first_exposure_timestamp" in raw.split(
        "kpi_signups_users AS (")[1]
    assert "SUM(kpi_signups) AS kpi_signups" in raw
    assert "SUM(kpi_pricing_views) AS kpi_pricing_views" in raw

    shared = ex.build_binomial_from_shared_scan(p)
    assert "FROM shared_scan e" in shared.split("kpi_pricing_views_users AS (")[1]
    assert "e.ep_page_location LIKE '%/pricing%'" in shared
    assert ex.experiment_shared_scan_param_keys(p, None) == ["page_location"]


def test_legacy_kpi_toggles_keep_their_output_columns():
    p = BinomialExtractionParams(
        **_exp_kwargs(), kpi_login=True, kpi_create_account=True, kpi_ideal=True)
    for sql in (ex.build_binomial(p), ex.build_binomial_from_shared_scan(p)):
        assert "SUM(paid_with_ideal) AS paid_with_ideal" in sql
        assert "SUM(has_logged_in) AS login_page_visits" in sql
        assert "SUM(has_created_account) AS account_creation_page_visits" in sql
    assert ex.experiment_shared_scan_param_keys(
        p, None) == ["page_location", "payment_type"]


def test_sequential_legacy_kpis_now_define_their_ctes():
    # Before the KPI mapping, kpi_ideal/kpi_login referenced CTEs (iu/ld) that
    # sequential never defined, so BigQuery rejected the script.
    seq_kwargs = {k: v for k, v in _exp_kwargs().items() if k != "match_strategy"}
    sql = ex.build_sequential(
        SequentialExtractionParams(**seq_kwargs, kpi_ideal=True,
                                   kpi_login=True, custom_kpis=[SIGNUP])
    )
    for cte in ("ideal_users AS (", "login_data AS (", "kpi_signups_users AS ("):
        assert cte in sql
    # schema and extract list KPI columns in the same order (INSERT ... SELECT * is positional)
    schema = sql.split("CREATE TABLE IF NOT EXISTS")[
                       1].split("processed_at TIMESTAMP")[0]
    assert schema.index("paid_with_ideal") < schema.index(
        "has_logged_in") < schema.index("kpi_signups")
    assert "AS kpi_signups,\n  CURRENT_TIMESTAMP()" in sql
    assert "THEN variant_user_pseudo_id END) AS login_page_visits" in sql


def test_interaction_custom_kpis():
    sql = ex.build_interaction(
        InteractionExtractionParams(
            connection=CONN,
            date_range=RANGE,
            param_key="k",
            experiments=[make_experiment(), make_experiment(
                "exp2", "EXP2", "EXP2_a", "EXP2_b")],
            custom_kpis=[SIGNUP],
        )
    )
    assert "LEFT JOIN kpi_signups_users k1 ON cu.variant_user_pseudo_id = k1.kpi_user_pseudo_id" in sql
    assert "AS kpi_signups" in sql


def test_baseline_conversion_event_and_custom_kpis():
    agg = ex.build_baseline(
        BaselineExtractionParams(connection=CONN, date_range=RANGE,
                                 conversion_event="sign_up", custom_kpis=[PRICING])
    )
    assert "'purchase'" not in agg
    assert "main.event_name = 'sign_up' THEN main.user_pseudo_id END) AS total_conversions" in agg
    for prefix in ("total_", "mobile_", "desktop_"):
        assert f"AS {prefix}kpi_pricing_views" in agg
    daily = ex.build_baseline(
        BaselineExtractionParams(
            connection=CONN, date_range=RANGE, output_shape=BaselineOutputShape.DAILY, custom_kpis=[
                SIGNUP]
        )
    )
    assert "main.event_name = 'sign_up' THEN main.user_pseudo_id END) AS kpi_signups" in daily


def test_revenue_event_param_source_everywhere():
    rev = dict(revenue_event="subscribe",
               revenue_source=RevenueSource.EVENT_PARAM, revenue_param="value")
    value_expr = "FROM UNNEST(main.event_params) AS rp WHERE rp.key = 'value'"
    baseline = ex.build_baseline(
        BaselineExtractionParams(connection=CONN, date_range=RANGE,
                                 output_type=BaselineOutputType.REVENUE, **rev)
    )
    assert "ecommerce." not in baseline
    assert value_expr in baseline
    assert "main.event_name = 'subscribe'" in baseline

    timeseries = ts_sql.build_timeseries(
        TimeSeriesExtractionParams(
            connection=CONN, date_range=RANGE, metrics=[TimeSeriesMetric.REVENUE, TimeSeriesMetric.TRANSACTIONS], **rev
        )
    )
    assert "ecommerce." not in timeseries
    assert value_expr in timeseries
    assert "CONCAT(main.user_pseudo_id, '-', CAST(main.event_timestamp AS STRING))" in timeseries

    seq_kwargs = {k: v for k, v in _exp_kwargs().items() if k != "match_strategy"}
    for sql in (
        ex.build_binomial(BinomialExtractionParams(**_exp_kwargs(), **rev)),
        ex.build_continuous(ContinuousExtractionParams(**_exp_kwargs(), **rev)),
        ex.build_sequential(SequentialExtractionParams(**seq_kwargs, **rev)),
        ex.build_shared_scan_select(
            CONN.project, CONN.dataset, "2026-01-01", "2026-01-31", "k",
            revenue_source=RevenueSource.EVENT_PARAM,
        ),
    ):
        assert "ecommerce." not in sql
        assert "rp.key = 'value'" in sql
    assert "event_name = 'subscribe'" in ex.build_continuous(
        ContinuousExtractionParams(**_exp_kwargs(), **rev))


def test_revenue_defaults_read_the_ecommerce_purchase_block():
    sql = ex.build_binomial(BinomialExtractionParams(**_exp_kwargs()))
    assert "SUM(e.ecommerce.purchase_revenue)" in sql
    assert "e.event_name = 'purchase'" in sql


# --------------------------------------------------------------------- #
#  Interaction: match strategy, post-exposure filter, shared scan
# --------------------------------------------------------------------- #


def _interaction(**kw) -> InteractionExtractionParams:
    return InteractionExtractionParams(
        connection=CONN,
        date_range=RANGE,
        param_key="k",
        experiments=[make_experiment(), make_experiment(
            "exp2", "EXP2", "EXP2_a", "EXP2_b")],
        **kw,
    )


def test_interaction_defaults_keep_exact_match_and_no_post_exposure():
    p = _interaction()
    assert p.match_strategy == MatchStrategy.EXACT and p.post_exposure_filter is False
    sql = ex.build_interaction(p)
    assert "'EXP1_control' IN UNNEST(seen_variants)" in sql
    assert "first_exposure_timestamp" not in sql


def test_interaction_total_transactions_sums_per_user_counts():
    # Was COUNT(DISTINCT ed.transaction_id) over a per-(user, transaction) CTE,
    # whose transaction_id column was always 1 -- so every label reported 1.
    sql = ex.build_interaction(_interaction())
    assert "COALESCE(SUM(ed.transaction_id), 0) AS total_transactions" in sql
    assert "GROUP BY e.user_pseudo_id\n" in sql.split("ecommerce_data AS (")[1]


def test_interaction_like_match_strategy():
    sql = ex.build_interaction(_interaction(match_strategy=MatchStrategy.LIKE))
    assert "(params.value.string_value LIKE '%EXP1%' OR params.value.string_value LIKE '%EXP2%')" in sql
    assert "EXISTS (SELECT 1 FROM UNNEST(seen_variants) AS sv WHERE sv LIKE '%EXP1_control%')" in sql
    assert "IN UNNEST(seen_variants)" not in sql


def test_interaction_post_exposure_filter_applies_to_every_kpi():
    sql = ex.build_interaction(_interaction(
        post_exposure_filter=True, custom_kpis=[SIGNUP]))
    assert "MIN(event_timestamp) AS first_exposure_timestamp" in sql
    for cte in ("ecommerce_data AS (", "add_to_cart_data AS (", "kpi_signups_users AS ("):
        body = sql.split(cte)[1].split("\n),")[0]
        assert "INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id" in body, cte
        assert "e.event_timestamp >= vd.first_exposure_timestamp" in body, cte


def test_interaction_from_shared_scan():
    p = _interaction(
        post_exposure_filter=True, custom_kpis=[PRICING], country_filter="Netherlands", match_strategy="like"
    )
    chain = ex.build_interaction_from_shared_scan(p)
    assert not chain.lstrip().upper().startswith(
        "WITH") and not chain.rstrip().endswith(";")
    assert "`" not in chain  # no raw-table reads: everything comes from shared_scan
    assert "FROM shared_scan\n" in chain and "FROM shared_scan e" in chain
    assert "e.ep_page_location LIKE '%/pricing%'" in chain
    assert "STRUCT(device_category AS device_category, geo_country AS country)" in chain
    assert ex.experiment_shared_scan_param_keys(p, None) == ["page_location"]
    assert ex.experiment_shared_scan_needs_geo_country(p, None) is True

    select = ex.build_shared_scan_select(
        CONN.project, CONN.dataset, "2026-01-01", "2026-01-31", "k",
        need_geo_country=True, event_param_keys=("page_location",),
    )
    sql = ex.build_experiment_single_output_sql(select, chain)
    assert "WITH shared_scan AS (" in sql and sql.rstrip().endswith(";")
    assert "AS ep_page_location" in sql and "geo.country AS geo_country" in sql
