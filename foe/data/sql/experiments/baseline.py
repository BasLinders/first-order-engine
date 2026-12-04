"""Baseline extraction: pre-experiment traffic and conversion baselines."""

from __future__ import annotations

from typing import Tuple

from foe.core.models import (
    UserFilterType,
    BaselineExtractionParams,
    BaselineOutputShape,
    BaselineOutputType,
)
from .. import kpis as _kpis
from ..ga4 import (
    revenue_exprs,
    segment_conditions,
    suffix_filter,
    table_ref,
)
from ._helpers import _esc, _esc_re


def _baseline_user_filter(p: BaselineExtractionParams, table: str, suffix: str) -> Tuple[str, str]:
    """
    Builds the optional user-filter CTE + join clause shared by all baseline
    shapes. CONTAINS/REGEX scope to users who visited a matching page_view
    URL; EVENT scopes to users who fired a specific event at least once
    during the date range -- more robust than a URL match whenever the URL
    itself can't differentiate page types.
    """
    if not (p.filter_type and p.filter_value):
        return "", ""
    if p.filter_type == UserFilterType.EVENT:
        cte = f"""
filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = '{_esc(p.filter_value)}'
),"""
    else:
        if p.filter_type == UserFilterType.REGEX:
            page_condition = f"AND REGEXP_CONTAINS(params.value.string_value, r'{_esc_re(p.filter_value)}')"
        else:
            page_condition = f"AND params.value.string_value LIKE '%{_esc(p.filter_value)}%'"
        cte = f"""
filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND event_name = 'page_view'
    AND params.key = 'page_location'
    {page_condition}
),"""
    join = "INNER JOIN filtered_users ON main.user_pseudo_id = filtered_users.user_pseudo_id"
    return cte, join


def _baseline_segment_filter(p: BaselineExtractionParams) -> str:
    """Event-level device/country filter on the baseline's main scan -- "" when both are 'all'."""
    return "".join(
        f"\n  AND {c}"
        for c in segment_conditions(
            p.device_filter.value,
            p.country_filter,
            device_col="main.device.category",
            country_col="main.geo.country",
        )
    )


def _baseline_event(p: BaselineExtractionParams) -> str:
    """The event a baseline counts: revenue_event for revenue output, conversion_event for binomial."""
    return p.revenue_event if p.output_type == BaselineOutputType.REVENUE else p.conversion_event


def build_baseline(p: BaselineExtractionParams, limit: int = 0) -> str:
    if p.output_shape == BaselineOutputShape.DAILY:
        return _build_baseline_daily(p, limit)
    if p.output_shape == BaselineOutputShape.PER_USER:
        return _build_baseline_per_user(p, limit)
    return _build_baseline_aggregate(p, limit)


def _build_baseline_aggregate(p: BaselineExtractionParams, limit: int = 0) -> str:
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
    user_filter_cte, join_clause = _baseline_user_filter(p, table, suffix)
    segment_filter = _baseline_segment_filter(p)
    rev, txn, qty = revenue_exprs(p.revenue_source.value, p.revenue_param, alias="main")
    conv = _esc(_baseline_event(p))
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    if p.output_type == BaselineOutputType.REVENUE:
        select_cols = f"""
  -- All devices
  COUNT(DISTINCT main.user_pseudo_id) AS total_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' THEN {txn} END) AS total_transactions,
  SUM(CASE WHEN main.event_name = '{conv}' THEN {rev} ELSE 0 END) AS total_purchase_revenue,
  ROUND(SUM(CASE WHEN main.event_name = '{conv}' THEN {rev} ELSE 0 END) / NULLIF(COUNT(DISTINCT main.user_pseudo_id), 0), 2) AS total_revenue_per_visitor,
  ROUND(SUM(CASE WHEN main.event_name = '{conv}' THEN {rev} ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' THEN {txn} END), 0), 2) AS total_average_order_value,
  -- Mobile
  COUNT(DISTINCT CASE WHEN main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' AND main.device.category = 'mobile' THEN {txn} END) AS mobile_transactions,
  SUM(CASE WHEN main.event_name = '{conv}' AND main.device.category = 'mobile' THEN {rev} ELSE 0 END) AS mobile_purchase_revenue,
  ROUND(SUM(CASE WHEN main.event_name = '{conv}' AND main.device.category = 'mobile' THEN {rev} ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.device.category = 'mobile' THEN main.user_pseudo_id END), 0), 2) AS mobile_revenue_per_visitor,
  ROUND(SUM(CASE WHEN main.event_name = '{conv}' AND main.device.category = 'mobile' THEN {rev} ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' AND main.device.category = 'mobile' THEN {txn} END), 0), 2) AS mobile_average_order_value,
  -- Desktop
  COUNT(DISTINCT CASE WHEN main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' AND main.device.category = 'desktop' THEN {txn} END) AS desktop_transactions,
  SUM(CASE WHEN main.event_name = '{conv}' AND main.device.category = 'desktop' THEN {rev} ELSE 0 END) AS desktop_purchase_revenue,
  ROUND(SUM(CASE WHEN main.event_name = '{conv}' AND main.device.category = 'desktop' THEN {rev} ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.device.category = 'desktop' THEN main.user_pseudo_id END), 0), 2) AS desktop_revenue_per_visitor,
  ROUND(SUM(CASE WHEN main.event_name = '{conv}' AND main.device.category = 'desktop' THEN {rev} ELSE 0 END) / NULLIF(COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' AND main.device.category = 'desktop' THEN {txn} END), 0), 2) AS desktop_average_order_value"""
    else:
        select_cols = f"""
  -- All devices
  COUNT(DISTINCT main.user_pseudo_id) AS total_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' THEN main.user_pseudo_id END) AS total_conversions,
  -- Mobile
  COUNT(DISTINCT CASE WHEN main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' AND main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_conversions,
  -- Desktop
  COUNT(DISTINCT CASE WHEN main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' AND main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_conversions"""
        if p.kpi_add_to_cart:
            select_cols += """,
  -- Add to cart (all devices / mobile / desktop)
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' THEN main.user_pseudo_id END) AS total_add_to_cart_conversions,
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' AND main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_add_to_cart_conversions,
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' AND main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_add_to_cart_conversions"""

    if p.output_type == BaselineOutputType.BINOMIAL:
        for k in p.custom_kpis:
            cond = _kpis.kpi_row_condition(k, "main")
            select_cols += f""",
  -- {k.column} (all devices / mobile / desktop)
  COUNT(DISTINCT CASE WHEN {cond} THEN main.user_pseudo_id END) AS total_{k.column},
  COUNT(DISTINCT CASE WHEN {cond} AND main.device.category = 'mobile' THEN main.user_pseudo_id END) AS mobile_{k.column},
  COUNT(DISTINCT CASE WHEN {cond} AND main.device.category = 'desktop' THEN main.user_pseudo_id END) AS desktop_{k.column}"""

    return f"""-- Baseline export ({p.output_type.value}, aggregate) — sample size preparation
DECLARE start_date STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date   STRING DEFAULT '{p.date_range.end_date.isoformat()}';

WITH{user_filter_cte}
dummy AS (SELECT 1)  -- placeholder when no user filter

SELECT{select_cols}
FROM {table} AS main
{join_clause}
WHERE main.{suffix}{segment_filter}{limit_clause};
"""


def _build_baseline_daily(p: BaselineExtractionParams, limit: int = 0) -> str:
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
    user_filter_cte, join_clause = _baseline_user_filter(p, table, suffix)
    segment_filter = _baseline_segment_filter(p)
    rev, txn, qty = revenue_exprs(p.revenue_source.value, p.revenue_param, alias="main")
    conv = _esc(_baseline_event(p))
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    if p.output_type == BaselineOutputType.REVENUE:
        select_cols = f"""
  PARSE_DATE('%Y%m%d', main.event_date) AS report_date,
  COUNT(DISTINCT main.user_pseudo_id) AS visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' THEN {txn} END) AS transactions,
  SUM(CASE WHEN main.event_name = '{conv}' THEN {rev} ELSE 0 END) AS purchase_revenue"""
    else:
        select_cols = f"""
  PARSE_DATE('%Y%m%d', main.event_date) AS report_date,
  COUNT(DISTINCT main.user_pseudo_id) AS visitors,
  COUNT(DISTINCT CASE WHEN main.event_name = '{conv}' THEN main.user_pseudo_id END) AS conversions"""
        if p.kpi_add_to_cart:
            select_cols += """,
  COUNT(DISTINCT CASE WHEN main.event_name = 'add_to_cart' THEN main.user_pseudo_id END) AS add_to_cart_conversions"""

    if p.output_type == BaselineOutputType.BINOMIAL:
        for k in p.custom_kpis:
            cond = _kpis.kpi_row_condition(k, "main")
            select_cols += f""",
  COUNT(DISTINCT CASE WHEN {cond} THEN main.user_pseudo_id END) AS {k.column}"""

    return f"""-- Baseline export ({p.output_type.value}, daily rows) — sample size preparation
DECLARE start_date STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date   STRING DEFAULT '{p.date_range.end_date.isoformat()}';

WITH{user_filter_cte}
dummy AS (SELECT 1)  -- placeholder when no user filter

SELECT{select_cols}
FROM {table} AS main
{join_clause}
WHERE main.{suffix}{segment_filter}
GROUP BY report_date
ORDER BY report_date{limit_clause};
"""


def _build_baseline_per_user(p: BaselineExtractionParams, limit: int = 0) -> str:
    """One row per completed order -- for fitting a distribution (e.g. Negative
    Binomial or Gamma) from raw data in PretestEngine's continuous-KPI mode.
    Revenue-only: a binomial baseline has no per-order raw value to fit."""
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
    user_filter_cte, join_clause = _baseline_user_filter(p, table, suffix)
    segment_filter = _baseline_segment_filter(p)
    rev, txn, qty = revenue_exprs(p.revenue_source.value, p.revenue_param, alias="main")
    conv = _esc(_baseline_event(p))
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    return f"""-- Baseline export (revenue, per-order raw values) — sample size preparation
DECLARE start_date STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date   STRING DEFAULT '{p.date_range.end_date.isoformat()}';

WITH{user_filter_cte}
dummy AS (SELECT 1)  -- placeholder when no user filter

SELECT
  main.user_pseudo_id AS user_pseudo_id,
  {txn} AS transaction_id,
  {rev} AS purchase_revenue,
  {qty} AS total_item_quantity
FROM {table} AS main
{join_clause}
WHERE main.{suffix}{segment_filter}
  AND main.event_name = '{conv}'
  AND {rev} IS NOT NULL
  AND {rev} <> 0.0{limit_clause};
"""
