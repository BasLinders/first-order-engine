"""Sequential experiment extraction."""

from __future__ import annotations

from foe.core.models import (
    SequentialExtractionParams,
)
from .. import kpis as _kpis
from ..ga4 import (
    revenue_exprs,
    suffix_filter,
    table_ref,
    validate_table_ref,
)
from ._helpers import _esc, _exposure_segment


def build_sequential(p: SequentialExtractionParams, limit: int = 0) -> str:
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
    exp = p.experiments[0]

    all_variant_strings = [v.string for v in exp.variants]
    variant_in_list = ", ".join(f"'{_esc(s)}'" for s in all_variant_strings)

    case_lines = []
    for v in exp.variants:
        case_lines.append(
            f"      WHEN exp_variant_string = '{_esc(v.string)}' THEN '{_esc(v.label)}'")
    case_block = "\n".join(case_lines)

    cumulative_table = (
        f"`{validate_table_ref(p.cumulative_table, field_name='cumulative_table')}`"
        if p.cumulative_table
        else "`project.dataset.cumulative_test_data`"
    )

    persistence_flag = str(p.use_persistence).upper()
    reset_flag = str(p.reset_cumulative_data).upper()
    seg_cols, seg_filter = _exposure_segment(
        p.device_filter.value, p.country_filter, "device.category", "geo.country"
    )

    # Event-defined KPIs (legacy toggles + custom_kpis): one INT64 flag column
    # each in the cumulative table, schema and extract in the same order so
    # INSERT ... SELECT * lines up positionally.
    suffix_e = suffix_filter(
        p.date_range.start_date.isoformat(), p.date_range.end_date.isoformat(), alias="e"
    )
    kpis = _kpis.resolved_kpis(p)
    kpi_ctes, kpi_joins, kpi_flags = _kpis.kpi_ctes(kpis, table, suffix=suffix_e)
    optional_cols_schema = "".join(f"  {k.flag} INT64,\n" for k in kpis)
    optional_cols_extract = "".join(f"  {f},\n" for f in kpi_flags)
    rev, txn, qty = revenue_exprs(p.revenue_source.value, p.revenue_param)

    final_selects = ["  experience_variant_label",
        "  COUNT(DISTINCT variant_user_pseudo_id) AS visitors"]
    if p.kpi_transactions:
        final_selects += [
            "  COUNT(DISTINCT CASE WHEN transaction_id IS NOT NULL THEN variant_user_pseudo_id END) AS users_with_transaction",
            "  SUM(transaction_id) AS total_transactions",
        ]
    if p.kpi_aov:
        final_selects.append(
            "  ROUND(SUM(purchase_revenue) / NULLIF(COUNT(DISTINCT CASE WHEN transaction_id IS NOT NULL THEN variant_user_pseudo_id END), 0), 2) AS average_order_value"
        )
    if p.kpi_device_split:
        final_selects += [
            "  COUNT(DISTINCT CASE WHEN is_mobile_user  = 1 THEN variant_user_pseudo_id END) AS mobile_users",
            "  COUNT(DISTINCT CASE WHEN is_desktop_user = 1 THEN variant_user_pseudo_id END) AS desktop_users",
        ]
    if p.kpi_add_to_cart:
        final_selects.append(
            "  COUNT(DISTINCT CASE WHEN added_to_cart = 1 THEN variant_user_pseudo_id END) AS add_to_cart")
    final_selects += [
        f"  COUNT(DISTINCT CASE WHEN {k.flag} = 1 THEN variant_user_pseudo_id END) AS {k.out}" for k in kpis
    ]

    select_block = ",\n".join(final_selects)
    limit_clause = f"\nLIMIT {limit}" if limit else ""

    return f"""-- Sequential test export
DECLARE start_date            STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date              STRING DEFAULT '{p.date_range.end_date.isoformat()}';
DECLARE use_persistence       BOOL   DEFAULT {persistence_flag};
DECLARE reset_cumulative_data BOOL   DEFAULT {reset_flag};

--------------------------------------------------------------------------------
-- 1. TABLE MANAGEMENT
--------------------------------------------------------------------------------
IF use_persistence THEN
  CREATE TABLE IF NOT EXISTS {cumulative_table} (
    variant_user_pseudo_id STRING,
    experience_variant_label STRING,
    purchase_revenue FLOAT64,
    total_item_quantity INT64,
    transaction_id INT64,
    is_mobile_user INT64,
    is_desktop_user INT64,
    added_to_cart INT64,
{optional_cols_schema}    processed_at TIMESTAMP
  );
  IF reset_cumulative_data THEN
    TRUNCATE TABLE {cumulative_table};
  END IF;
END IF;

--------------------------------------------------------------------------------
-- 2. DATA EXTRACTION
--------------------------------------------------------------------------------
CREATE TEMP TABLE combined_new_data AS

WITH
user_initial_exposure AS (
  SELECT
    user_pseudo_id,
    params.value.string_value AS exp_variant_string,
    {seg_cols}ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND params.key = '{_esc(p.param_key)}'
    AND params.value.string_value IN ({variant_in_list})
    AND user_pseudo_id IS NOT NULL
),

variant_data AS (
  SELECT
    user_pseudo_id AS variant_user_pseudo_id,
    CASE
{case_block}
      ELSE 'Other'
    END AS experience_variant_label
  FROM user_initial_exposure
  WHERE rn = 1{seg_filter}
),

ecommerce_data AS (
  SELECT
    user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM({rev})          AS purchase_revenue,
    SUM({qty})       AS total_item_quantity,
    COUNT(DISTINCT {txn}) AS transaction_id
  FROM {table}
  WHERE {suffix}
    AND event_name = '{_esc(p.revenue_event)}'
    AND user_pseudo_id IS NOT NULL
  GROUP BY 1
),

add_to_cart_data AS (
  SELECT user_pseudo_id AS atc_user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = 'add_to_cart'
    AND user_pseudo_id IS NOT NULL
  GROUP BY 1
),
{kpi_ctes}
device_data AS (
  SELECT
    user_pseudo_id AS device_user_pseudo_id,
    MAX(CASE WHEN device.category = 'mobile'  THEN 1 ELSE 0 END) AS is_mobile_user,
    MAX(CASE WHEN device.category = 'desktop' THEN 1 ELSE 0 END) AS is_desktop_user
  FROM {table}
  WHERE {suffix}
  GROUP BY 1
)

SELECT
  vd.variant_user_pseudo_id,
  vd.experience_variant_label,
  COALESCE(ed.purchase_revenue, 0)    AS purchase_revenue,
  COALESCE(ed.total_item_quantity, 0) AS total_item_quantity,
  ed.transaction_id,
  COALESCE(dd.is_mobile_user, 0)      AS is_mobile_user,
  COALESCE(dd.is_desktop_user, 0)     AS is_desktop_user,
  CASE WHEN atc.atc_user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS added_to_cart,
{optional_cols_extract}  CURRENT_TIMESTAMP() AS processed_at
FROM variant_data vd
LEFT JOIN ecommerce_data   ed  ON vd.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id
LEFT JOIN device_data      dd  ON vd.variant_user_pseudo_id = dd.device_user_pseudo_id
LEFT JOIN add_to_cart_data atc ON vd.variant_user_pseudo_id = atc.atc_user_pseudo_id
{kpi_joins}WHERE vd.experience_variant_label != 'Other';

--------------------------------------------------------------------------------
-- 3. CUMULATIVE UPDATE
--------------------------------------------------------------------------------
IF use_persistence THEN
  INSERT INTO {cumulative_table}
  SELECT * FROM combined_new_data
  WHERE variant_user_pseudo_id NOT IN (
    SELECT variant_user_pseudo_id FROM {cumulative_table}
  );
END IF;

--------------------------------------------------------------------------------
-- 4. FINAL AGGREGATION
--------------------------------------------------------------------------------
WITH final_source AS (
  SELECT * FROM combined_new_data  WHERE NOT use_persistence
  UNION ALL
  SELECT * FROM {cumulative_table} WHERE use_persistence
)

SELECT
{select_block}
FROM final_source
GROUP BY 1
ORDER BY 1{limit_clause};
"""
