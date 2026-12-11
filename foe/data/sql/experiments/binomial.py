"""Binomial experiment extraction."""

from __future__ import annotations

from foe.core.models import (
    BinomialExtractionParams,
    MatchStrategy,
)
from .. import kpis as _kpis
from ..ga4 import (
    revenue_exprs,
    suffix_filter,
    table_ref,
)
from ._helpers import _esc, _exposure_segment, _user_filter_cte, _variant_case_block


def build_binomial(p: BinomialExtractionParams, limit: int = 0) -> str:
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
    suffix_e = suffix_filter(p.date_range.start_date.isoformat(),
                             p.date_range.end_date.isoformat(), alias="e")
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{_esc(s)}'" for s in all_variant_strings)

    if p.match_strategy == MatchStrategy.LIKE:
        exp_filter = f"AND params.value.string_value LIKE '%{_esc(exp.prefix)}%'"
    else:
        exp_filter = f"AND params.value.string_value IN ({variant_in_list})"

    # CASE WHEN in variant_data operates on exp_variant_string (extracted from
    # user_initial_exposure), not directly on params.value.string_value.
    case_block = _variant_case_block(
        exp, p.match_strategy, source_col="exp_variant_string")

    # -----------------------------------------------------------------------
    # Exposure CTEs
    # Always use user_initial_exposure + ROW_NUMBER to guarantee one row per
    # user (deduplicates repeated exposures, preventing fan-out in downstream
    # joins). When post_exposure_filter is on, first_exposure_timestamp is
    # carried into variant_data so event CTEs can filter against it.
    # -----------------------------------------------------------------------
    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""
    seg_cols, seg_filter = _exposure_segment(
        p.device_filter.value, p.country_filter, "device.category", "geo.country"
    )

    exposure_ctes = f"""
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    params.value.string_value AS exp_variant_string,
    {seg_cols}event_timestamp,
    ROW_NUMBER() OVER (
      PARTITION BY user_pseudo_id
      ORDER BY event_timestamp ASC
    ) AS rn
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND params.key = '{_esc(p.param_key)}'
    AND params.value.string_value IS NOT NULL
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

    # -----------------------------------------------------------------------
    # Conditional CTEs -- ecommerce, device, optional KPIs
    # When post_exposure_filter is on: event CTEs join variant_data to filter
    # purchases/events to those occurring after first exposure.
    # device_data is exempt -- device category is a user attribute, not a
    # timestamped event.
    # -----------------------------------------------------------------------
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
            rev, txn, _ = revenue_exprs(
                p.revenue_source.value, p.revenue_param, alias="e")
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    e.user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM({rev})          AS purchase_revenue,
    COUNT(DISTINCT {txn}) AS transaction_id
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE {suffix_e}
    AND e.event_name = '{rev_event}'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            rev, txn, _ = revenue_exprs(p.revenue_source.value, p.revenue_param)
            ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM({rev})          AS purchase_revenue,
    COUNT(DISTINCT {txn}) AS transaction_id
  FROM {table}
  WHERE {suffix}
    AND event_name = '{rev_event}'
    AND user_pseudo_id IS NOT NULL
  GROUP BY user_pseudo_id
),
"""
        ecommerce_join = "  LEFT JOIN ecommerce_data ed ON vd.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id\n"

    if p.kpi_device_split:
        # Device is a user attribute -- no post-exposure filter applied.
        device_cte = f"""
device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    MAX(CASE WHEN device.category = 'mobile'  THEN 1 ELSE 0 END) AS is_mobile_user,
    MAX(CASE WHEN device.category = 'desktop' THEN 1 ELSE 0 END) AS is_desktop_user
  FROM {table}
  WHERE {suffix}
  GROUP BY user_pseudo_id
),
"""
        device_join = "  LEFT JOIN device_data dd ON vd.variant_user_pseudo_id = dd.device_user_pseudo_id\n"

    if p.kpi_add_to_cart:
        if p.post_exposure_filter:
            optional_ctes += f"""
add_to_cart_data AS (
  SELECT e.user_pseudo_id AS atc_user_pseudo_id
  FROM {table} e
  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id
  WHERE {suffix_e}
    AND e.event_name = 'add_to_cart'
    AND e.user_pseudo_id IS NOT NULL
    AND e.event_timestamp >= vd.first_exposure_timestamp
  GROUP BY e.user_pseudo_id
),
"""
        else:
            optional_ctes += f"""
add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'add_to_cart'
    AND user_pseudo_id IS NOT NULL
  GROUP BY user_pseudo_id
),
"""
        optional_joins += "  LEFT JOIN add_to_cart_data atc ON vd.variant_user_pseudo_id = atc.atc_user_pseudo_id\n"

    kpis = _kpis.resolved_kpis(p)
    kpi_ctes, kpi_joins, kpi_flags = _kpis.kpi_ctes(
        kpis, table, suffix=suffix_e, post_exposure=p.post_exposure_filter
    )
    optional_ctes += kpi_ctes
    optional_joins += kpi_joins

    # -----------------------------------------------------------------------
    # final_data SELECT list -- only include columns whose CTEs are present.
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Outer aggregated SELECT -- plain column names, no table alias prefixes.
    # -----------------------------------------------------------------------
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
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    # Same user filter as build_binomial_from_shared_scan, on the raw table.
    filter_cte = _user_filter_cte(p.filter_type, p.filter_value, table, suffix)
    filter_cte_block = f"{filter_cte},\n" if filter_cte else ""
    filter_join = (
        "  INNER JOIN filtered_users fu ON vd.variant_user_pseudo_id = fu.user_pseudo_id\n"
        if filter_cte
        else ""
    )

    return f"""-- Binomial experiment export
DECLARE start_date STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date   STRING DEFAULT '{p.date_range.end_date.isoformat()}';

WITH
{exposure_ctes}{ecommerce_cte}{device_cte}{optional_ctes}{filter_cte_block}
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
ORDER BY experience_variant_label{limit_clause};
"""
