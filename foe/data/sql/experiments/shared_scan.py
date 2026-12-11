"""
Shared scan: one-pass read of events_* backing both binomial and continuous.

When a caller wants binomial AND continuous output for the same experiment,
both would otherwise independently re-scan events_* (and, internally,
build_binomial itself already re-scans it once per KPI CTE). These
functions factor that scan out once; build_*_from_shared_scan then read
from a `shared_scan` relation instead of the raw table. The caller decides
whether `shared_scan` is a CTE (single output, one ordinary query) or a
session-scoped TEMP TABLE (both outputs, two queries against one scan) --
these functions don't know or care which.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from foe.core.models import (
    BinomialExtractionParams,
    ContinuousExtractionParams,
    ContinuousQueryMode,
    MatchStrategy,
    RevenueSource,
    UserFilterType,
)
from .. import kpis as _kpis
from ..ga4 import (
    is_all_filter,
    revenue_exprs,
    suffix_filter,
    table_ref,
    validate_identifier,
)
from ._helpers import _esc, _esc_re, _exposure_segment, _variant_case_block


def experiment_shared_scan_flags(
    bp: Optional[BinomialExtractionParams], cp: Optional[ContinuousExtractionParams] = None,
) -> Tuple[bool, bool]:
    """
    Returns (need_page_location, need_payment_type) -- the extra columns
    build_binomial_from_shared_scan/build_continuous_from_shared_scan need
    for binomial's cost-warning KPIs (login/create-account use page_location,
    iDEAL uses payment_type) and/or a CONTAINS/REGEX user filter on either
    params (an EVENT filter needs no extra column -- event_name is already
    always selected in shared_scan). Kept for existing callers --
    experiment_shared_scan_param_keys supersedes it, covering custom_kpis too.
    """
    need_page_location = False
    need_payment_type = False
    if bp is not None:
        need_page_location = (
            need_page_location
            or bp.kpi_login
            or bp.kpi_create_account
            or bp.filter_type in (UserFilterType.CONTAINS, UserFilterType.REGEX)
        )
        need_payment_type = need_payment_type or bp.kpi_ideal
    if cp is not None:
        need_page_location = need_page_location or cp.filter_type in (
            UserFilterType.CONTAINS,
            UserFilterType.REGEX,
        )
    return need_page_location, need_payment_type


def experiment_shared_scan_param_keys(
    bp: Optional[BinomialExtractionParams], cp: Optional[ContinuousExtractionParams] = None,
) -> List[str]:
    """
    Every event_params key shared_scan must project (as an ep_<key> column)
    for these params: page_location for a CONTAINS/REGEX user filter, plus
    the param_key of each event-defined KPI (built-in toggles and
    custom_kpis alike). Sorted and de-duplicated. `bp` may also be an
    InteractionExtractionParams (see DataEngine.extract_interaction).
    """
    keys = set()
    for q in (bp, cp):
        if q is not None and getattr(q, "filter_type", None) in (UserFilterType.CONTAINS, UserFilterType.REGEX):
            keys.add("page_location")
    if bp is not None:
        keys.update(k.param_key for k in _kpis.resolved_kpis(bp) if k.param_key)
    return sorted(keys)


def experiment_shared_scan_needs_geo_country(
    bp: Optional[BinomialExtractionParams], cp: Optional[ContinuousExtractionParams] = None,
) -> bool:
    """True when either params' country_filter is set, so shared_scan must
    project geo.country (as geo_country) for the exposure-level filter."""
    return any(q is not None and not is_all_filter(q.country_filter) for q in (bp, cp))


def build_shared_scan_select(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    need_page_location: bool = False,
    need_payment_type: bool = False,
    need_geo_country: bool = False,
    event_param_keys: Tuple[str, ...] = (),
    revenue_source: RevenueSource = RevenueSource.ECOMMERCE,
    revenue_param: str = "value",
) -> str:
    """
    Bare SELECT -- no CREATE TABLE / WITH wrapper -- over events_* for the
    date range, no event_name filter (matches the union of what every
    downstream CTE in build_binomial/build_continuous already scans
    independently). Used three ways by callers: as-is for a dry-run cost
    probe, wrapped in `WITH shared_scan AS (...)` for the single-output
    case, or wrapped in `CREATE TEMP TABLE shared_scan AS ...` for the
    two-output session case.
    """
    table = table_ref(project, dataset)
    suffix = suffix_filter(start_date, end_date)

    # event_params keys come out as ep_<key> columns (the prefix keeps a key
    # like 'event_name' from colliding with a real column). need_page_location
    # and need_payment_type are the older spelling of two such keys.
    keys = set(event_param_keys)
    if need_page_location:
        keys.add("page_location")
    if need_payment_type:
        keys.add("payment_type")
    optional_cols = ""
    for key in sorted(keys):
        validate_identifier(key, field_name="event param key")
        optional_cols += f""",
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = '{_esc(key)}'
     LIMIT 1) AS ep_{key}"""
    if need_geo_country:
        optional_cols += """,
    geo.country AS geo_country"""

    rev, txn, qty = revenue_exprs(RevenueSource(revenue_source).value, revenue_param)

    return f"""SELECT
    user_pseudo_id,
    event_name,
    event_timestamp,
    {txn} AS transaction_id,
    {rev} AS purchase_revenue,
    {qty} AS total_item_quantity,
    device.category               AS device_category,
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = '{_esc(param_key)}'
     LIMIT 1) AS exp_variant_string{optional_cols}
  FROM {table}
  WHERE {suffix}
    AND user_pseudo_id IS NOT NULL"""


def _shared_scan_user_filter(filter_type: Optional[UserFilterType], filter_value: str) -> str:
    """
    Optional filtered_users CTE, sourced from shared_scan rather than a
    fresh table scan -- shared_scan already carries every event row (incl.
    event_name) in the date range, so an EVENT filter is free; a
    CONTAINS/REGEX filter needs shared_scan's optional ep_page_location column
    (see experiment_shared_scan_param_keys). Returns "" when disabled, and the
    CTE body WITHOUT a trailing comma or trailing newline -- callers splice
    it into their own CTE chain and add a comma only if something follows it.

    CONTAINS/REGEX is restricted to event_name = 'page_view', matching
    _baseline_user_filter. Without this, shared_scan's page_location column
    -- populated for ANY event that happens to carry that param, e.g.
    click/scroll/video/file_download under GA4's enhanced measurement --
    would scope the main experiment population differently than a baseline
    export built from the same filter, silently undermining a
    baseline-vs-experiment comparison.
    """
    if not (filter_type and filter_value):
        return ""
    if filter_type == UserFilterType.EVENT:
        condition = f"event_name = '{_esc(filter_value)}'"
    elif filter_type == UserFilterType.REGEX:
        condition = f"event_name = 'page_view' AND REGEXP_CONTAINS(ep_page_location, r'{_esc_re(filter_value)}')"
    else:
        condition = f"event_name = 'page_view' AND ep_page_location LIKE '%{_esc(filter_value)}%'"
    return f"""
filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM shared_scan
  WHERE {condition}
)"""


def build_binomial_from_shared_scan(p: BinomialExtractionParams) -> str:
    """
    Same output as build_binomial, but every CTE reads FROM shared_scan
    instead of independently re-scanning the raw table. Returns the CTE
    chain body WITHOUT a leading `WITH` keyword or trailing semicolon --
    the caller prepends `WITH shared_scan AS (...),` (single output) or
    `WITH ` (shared_scan already a temp table, two-output session case).
    """
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{_esc(s)}'" for s in all_variant_strings)

    if p.match_strategy == MatchStrategy.LIKE:
        exp_filter = f"AND exp_variant_string LIKE '%{_esc(exp.prefix)}%'"
    else:
        exp_filter = f"AND exp_variant_string IN ({variant_in_list})"

    case_block = _variant_case_block(
        exp, p.match_strategy, source_col="exp_variant_string")

    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""
    seg_cols, seg_filter = _exposure_segment(
        p.device_filter.value, p.country_filter, "device_category", "geo_country"
    )

    exposure_ctes = f"""
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    exp_variant_string,
    {seg_cols}event_timestamp,
    ROW_NUMBER() OVER (
      PARTITION BY user_pseudo_id
      ORDER BY event_timestamp ASC
    ) AS rn
  FROM shared_scan
  WHERE exp_variant_string IS NOT NULL
    {exp_filter}
),

variant_data AS (
  SELECT
    user_pseudo_id AS variant_user_pseudo_id,
    {ts_col}
    CASE
{case_block}
      ELSE 'Other'
    END AS experience_variant_label
  FROM user_initial_exposure
  WHERE rn = 1{seg_filter}
),
"""

    ecommerce_cte = ""
    ecommerce_join = ""
    device_cte = ""
    device_join = ""
    optional_ctes = ""
    optional_joins = ""

    need_ecommerce = p.kpi_transactions or p.kpi_aov

    if need_ecommerce:
        rev_event = _esc(p.revenue_event)
        if p.post_exposure_filter:
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    e.user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(e.purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT e.transaction_id) AS transaction_id
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = '{rev_event}'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM(purchase_revenue)          AS purchase_revenue,
    COUNT(DISTINCT transaction_id) AS transaction_id
  FROM shared_scan
  WHERE event_name = '{rev_event}'
  GROUP BY user_pseudo_id
),
"""
        ecommerce_join = "  LEFT JOIN ecommerce_data ed ON vd.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id\n"

    if p.kpi_device_split:
        device_cte = """
device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    MAX(CASE WHEN device_category = 'mobile'  THEN 1 ELSE 0 END) AS is_mobile_user,
    MAX(CASE WHEN device_category = 'desktop' THEN 1 ELSE 0 END) AS is_desktop_user
  FROM shared_scan
  GROUP BY user_pseudo_id
),
"""
        device_join = "  LEFT JOIN device_data dd ON vd.variant_user_pseudo_id = dd.device_user_pseudo_id\n"

    if p.kpi_add_to_cart:
        if p.post_exposure_filter:
            optional_ctes += """
add_to_cart_data AS (
  SELECT e.user_pseudo_id AS atc_user_pseudo_id
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE e.event_name = 'add_to_cart'
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            optional_ctes += """
add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM shared_scan
  WHERE event_name = 'add_to_cart'
  GROUP BY user_pseudo_id
),
"""
        optional_joins += "  LEFT JOIN add_to_cart_data atc ON vd.variant_user_pseudo_id = atc.atc_user_pseudo_id\n"

    kpis = _kpis.resolved_kpis(p)
    kpi_ctes, kpi_joins, kpi_flags = _kpis.kpi_ctes(
        kpis, "shared_scan", post_exposure=p.post_exposure_filter, shared_scan=True
    )
    optional_ctes += kpi_ctes
    optional_joins += kpi_joins

    final_cols = [
        "    vd.variant_user_pseudo_id",
        "    vd.experience_variant_label",
    ]
    if need_ecommerce:
        final_cols += [
            "    ed.transaction_id  AS transaction_id",
            "    ed.purchase_revenue AS purchase_revenue",
        ]
    if p.kpi_device_split:
        final_cols += [
            "    dd.is_mobile_user",
            "    dd.is_desktop_user",
        ]
    if p.kpi_add_to_cart:
        final_cols.append(
            "    CASE WHEN atc.atc_user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS has_added_to_cart"
        )
    final_cols += [f"    {f}" for f in kpi_flags]

    final_select = ",\n".join(final_cols)

    select_cols = [
        "  experience_variant_label",
        "  COUNT(DISTINCT variant_user_pseudo_id) AS visitors",
    ]
    if p.kpi_transactions:
        select_cols += [
            "  COUNT(DISTINCT CASE WHEN transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS users_with_transaction",
            "  SUM(CASE WHEN transaction_id IS NOT NULL THEN transaction_id ELSE 0 END) AS total_transactions",
        ]
    if p.kpi_aov:
        select_cols.append(
            "  ROUND(SUM(purchase_revenue) / NULLIF(SUM(CASE WHEN transaction_id IS NOT NULL THEN transaction_id ELSE 0 END), 0), 2) AS average_order_value"
        )
    if p.kpi_device_split:
        select_cols += [
            "  COUNT(DISTINCT CASE WHEN is_mobile_user  = 1 THEN variant_user_pseudo_id END) AS mobile_users",
            "  COUNT(DISTINCT CASE WHEN is_desktop_user = 1 THEN variant_user_pseudo_id END) AS desktop_users",
        ]
        if p.kpi_transactions:
            select_cols += [
                "  COUNT(DISTINCT CASE WHEN is_mobile_user  = 1 AND transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS mobile_buyers",
                "  COUNT(DISTINCT CASE WHEN is_desktop_user = 1 AND transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS desktop_buyers",
            ]
    if p.kpi_add_to_cart:
        select_cols.append("  SUM(has_added_to_cart) AS add_to_cart")
    select_cols += [f"  SUM({k.flag}) AS {k.out}" for k in kpis]

    select_block = ",\n".join(select_cols)

    filter_cte = _shared_scan_user_filter(p.filter_type, p.filter_value)
    filter_cte_block = f"{filter_cte},\n" if filter_cte else ""
    filter_join = (
        "  INNER JOIN filtered_users fu ON vd.variant_user_pseudo_id = fu.user_pseudo_id\n"
        if filter_cte
        else ""
    )

    return f"""{exposure_ctes}{ecommerce_cte}{device_cte}{optional_ctes}{filter_cte_block}
final_data AS (
  SELECT
{final_select}
  FROM variant_data vd
{ecommerce_join}{device_join}{optional_joins}{filter_join}  WHERE vd.experience_variant_label != 'Other'
)

SELECT
{select_block}
FROM final_data
GROUP BY experience_variant_label
ORDER BY experience_variant_label"""


def build_continuous_from_shared_scan(p: ContinuousExtractionParams) -> str:
    """
    Same output as build_continuous, but sourced from shared_scan instead of
    independently scanning the raw table twice (single_scan + device_data).
    Returns the CTE chain body WITHOUT a leading `WITH` keyword or trailing
    semicolon -- see build_binomial_from_shared_scan for the wrapping contract.
    """
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{_esc(s)}'" for s in all_variant_strings)

    if p.match_strategy == MatchStrategy.LIKE:
        exp_filter = f"AND exp_variant_string LIKE '%{_esc(exp.prefix)}%'"
    else:
        exp_filter = f"AND exp_variant_string IN ({variant_in_list})"

    case_lines = []
    for v in exp.variants:
        if p.match_strategy == MatchStrategy.LIKE:
            cond = f"exp_variant_string LIKE '%{_esc(v.string)}%'"
        else:
            cond = f"exp_variant_string = '{_esc(v.string)}'"
        case_lines.append(f"      WHEN {cond} THEN '{_esc(v.label)}'")
    case_block = "\n".join(case_lines)

    join_type = "INNER JOIN" if p.query_mode == ContinuousQueryMode.REVENUE_ONLY else "LEFT JOIN"

    filter_cte = _shared_scan_user_filter(p.filter_type, p.filter_value)
    ecommerce_trailer = f",\n{filter_cte}\n" if filter_cte else "\n"
    filter_join = (
        "INNER JOIN filtered_users fu ON vd.user_pseudo_id = fu.user_pseudo_id\n" if filter_cte else ""
    )

    # Mirrors build_binomial_from_shared_scan's post_exposure_filter handling.
    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""
    seg_cols, seg_filter = _exposure_segment(
        p.device_filter.value, p.country_filter, None, "geo_country"
    )

    rev_event = _esc(p.revenue_event)
    if p.post_exposure_filter:
        ecommerce_cte = f"""ecommerce_data AS (
  SELECT
    e.user_pseudo_id,
    e.transaction_id,
    SUM(e.purchase_revenue)    AS purchase_revenue,
    SUM(e.total_item_quantity) AS total_item_quantity
  FROM shared_scan e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.user_pseudo_id
  WHERE e.event_name = '{rev_event}'
    AND e.purchase_revenue IS NOT NULL
    AND e.purchase_revenue <> 0.0
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id, e.transaction_id
)"""
    else:
        ecommerce_cte = f"""ecommerce_data AS (
  SELECT
    user_pseudo_id,
    transaction_id,
    SUM(purchase_revenue)    AS purchase_revenue,
    SUM(total_item_quantity) AS total_item_quantity
  FROM shared_scan
  WHERE event_name = '{rev_event}'
    AND purchase_revenue IS NOT NULL
    AND purchase_revenue <> 0.0
  GROUP BY user_pseudo_id, transaction_id
)"""

    return f"""
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    exp_variant_string,
    {seg_cols}event_timestamp,
    ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM shared_scan
  WHERE exp_variant_string IS NOT NULL
    {exp_filter}
),

variant_data AS (
  SELECT
    user_pseudo_id,
    {ts_col}
    CASE
{case_block}
      ELSE 'Other'
    END AS experience_variant_label
  FROM user_initial_exposure
  WHERE rn = 1{seg_filter}
    AND CASE
{case_block}
          ELSE 'Other'
        END != 'Other'
),

device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    CASE
      WHEN COUNTIF(device_category = 'desktop') >= COUNTIF(device_category = 'mobile') THEN 'desktop'
      ELSE 'mobile'
    END AS primary_device
  FROM shared_scan
  WHERE device_category IN ('desktop', 'mobile')
  GROUP BY user_pseudo_id
),

{ecommerce_cte}{ecommerce_trailer}
SELECT
  vd.user_pseudo_id        AS variant_user_pseudo_id,
  vd.experience_variant_label,
  ed.purchase_revenue,
  ed.total_item_quantity,
  ed.transaction_id
FROM variant_data vd
{join_type} ecommerce_data ed ON vd.user_pseudo_id = ed.user_pseudo_id
LEFT JOIN device_data       dd ON vd.user_pseudo_id = dd.device_user_pseudo_id
{filter_join}WHERE ('{p.device_filter.value}' = 'all' OR dd.primary_device = '{p.device_filter.value}')
ORDER BY ed.purchase_revenue DESC"""


def build_experiment_single_output_sql(shared_scan_select: str, cte_chain: str, limit: int = 0) -> str:
    """Wraps a from-shared-scan CTE chain for the one-output case: shared_scan
    as an ordinary CTE, one query, no BigQuery session required."""
    limit_clause = f"\nLIMIT {limit}" if limit else ""
    return f"""-- Experiment export (shared scan, single output)
WITH shared_scan AS (
{shared_scan_select}
),
{cte_chain}{limit_clause};
"""


def build_experiment_shared_scan_temp_table_sql(shared_scan_select: str) -> str:
    """Wraps the shared-scan SELECT as a session-scoped TEMP TABLE, for the
    two-output case -- materialized once, read by two separate queries."""
    return f"""-- Experiment export (shared scan, materialized for two outputs)
CREATE TEMP TABLE shared_scan AS
{shared_scan_select};
"""


def build_experiment_session_output_sql(cte_chain: str, limit: int = 0) -> str:
    """Wraps a from-shared-scan CTE chain to run as its own query against an
    already-materialized `shared_scan` temp table within a BigQuery session."""
    limit_clause = f"\nLIMIT {limit}" if limit else ""
    return f"""WITH {cte_chain}{limit_clause};
"""
