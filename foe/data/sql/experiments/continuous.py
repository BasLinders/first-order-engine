"""Continuous (revenue / per-user value) experiment extraction."""

from __future__ import annotations

from foe.core.models import (
    ContinuousExtractionParams,
    ContinuousQueryMode,
    MatchStrategy,
)
from ..ga4 import (
    revenue_exprs,
    suffix_filter,
    table_ref,
)
from ._helpers import _esc, _exposure_segment, _user_filter_cte


def build_continuous(p: ContinuousExtractionParams, limit: int = 0) -> str:
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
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

    limit_clause = f"\nLIMIT {limit}" if limit else ""

    # Same user filter as build_continuous_from_shared_scan, on the raw table.
    filter_cte = _user_filter_cte(p.filter_type, p.filter_value, table, suffix)
    filter_cte_block = f",\n\n{filter_cte}" if filter_cte else ""
    filter_join = (
        "\nINNER JOIN filtered_users fu ON vd.user_pseudo_id = fu.user_pseudo_id"
        if filter_cte
        else ""
    )

    # Mirrors build_binomial's post_exposure_filter handling: purchases from
    # *before* a user's first recorded experiment exposure are excluded when on.
    ts_col = "event_timestamp AS first_exposure_timestamp," if p.post_exposure_filter else ""
    seg_cols, seg_filter = _exposure_segment(
        p.device_filter.value, p.country_filter, None, "geo_country"
    )
    # single_scan only projects geo.country when a country filter needs it.
    scan_geo_col = "geo.country AS geo_country,\n    " if seg_cols else ""

    # single_scan projects revenue/transaction/quantity per revenue_source, so
    # ecommerce_data below reads plain columns whichever source is configured.
    rev, txn, qty = revenue_exprs(p.revenue_source.value, p.revenue_param)
    rev_event = _esc(p.revenue_event)

    if p.post_exposure_filter:
        ecommerce_cte = f"""ecommerce_data AS (
  SELECT
    e.user_pseudo_id,
    e.transaction_id,
    SUM(e.purchase_revenue)    AS purchase_revenue,
    SUM(e.total_item_quantity) AS total_item_quantity
  FROM single_scan e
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
  FROM single_scan
  WHERE event_name = '{rev_event}'
    AND purchase_revenue IS NOT NULL
    AND purchase_revenue <> 0.0
  GROUP BY user_pseudo_id, transaction_id
)"""

    return f"""-- Continuous experiment export
DECLARE start_date    STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date      STRING DEFAULT '{p.date_range.end_date.isoformat()}';
DECLARE device_filter STRING DEFAULT '{p.device_filter.value}';

WITH
single_scan AS (
  SELECT
    user_pseudo_id,
    event_name,
    event_timestamp,
    {scan_geo_col}{txn} AS transaction_id,
    {rev} AS purchase_revenue,
    {qty} AS total_item_quantity,
    (SELECT p.value.string_value
     FROM UNNEST(event_params) AS p
     WHERE p.key = '{_esc(p.param_key)}'
     LIMIT 1) AS exp_variant_string
  FROM {table}
  WHERE {suffix}
    AND (
      event_name = '{rev_event}'
      OR EXISTS (SELECT 1 FROM UNNEST(event_params) AS p WHERE p.key = '{_esc(p.param_key)}')
    )
    AND user_pseudo_id IS NOT NULL
),

user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    exp_variant_string,
    {seg_cols}event_timestamp,
    ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM single_scan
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
      WHEN COUNTIF(device.category = 'desktop') >= COUNTIF(device.category = 'mobile') THEN 'desktop'
      ELSE 'mobile'
    END AS primary_device
  FROM {table}
  WHERE {suffix}
    AND user_pseudo_id IS NOT NULL
    AND device.category IN ('desktop', 'mobile')
  GROUP BY user_pseudo_id
),

{ecommerce_cte}{filter_cte_block}

SELECT
  vd.user_pseudo_id        AS variant_user_pseudo_id,
  vd.experience_variant_label,
  ed.purchase_revenue,
  ed.total_item_quantity,
  ed.transaction_id
FROM variant_data vd
{join_type} ecommerce_data ed ON vd.user_pseudo_id = ed.user_pseudo_id
LEFT JOIN device_data       dd ON vd.user_pseudo_id = dd.device_user_pseudo_id{filter_join}
WHERE ('{p.device_filter.value}' = 'all' OR dd.primary_device = '{p.device_filter.value}')
ORDER BY ed.purchase_revenue DESC{limit_clause};
"""
