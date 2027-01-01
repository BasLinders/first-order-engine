"""Interaction (factorial) experiment extraction."""

from __future__ import annotations

from foe.core.models import (
    InteractionExtractionParams,
    MatchStrategy,
)
from .. import kpis as _kpis
from ..ga4 import (
    revenue_exprs,
    segment_conditions,
    suffix_filter,
    table_ref,
)
from ._helpers import _esc


def _interaction_cte_chain(p: InteractionExtractionParams, shared: bool) -> str:
    """
    The interaction CTE chain, from variant_data to the final ORDER BY (no
    leading WITH, no trailing semicolon). `shared` reads every CTE from a
    `shared_scan` relation (see build_shared_scan_select) instead of
    re-scanning the raw table once per CTE.

    Users are classified by every variant they were exposed to; KPIs are
    per user, so each user counts once per KPI however many events they
    fired. With post_exposure_filter, KPI events only count from the user's
    first exposure to any of the experiments -- the combined label exists
    from then on.
    """
    if shared:
        variant_col = "exp_variant_string"
        exposure_from = "shared_scan"
        exposure_where = ["exp_variant_string IS NOT NULL"]
        device_src, country_src = "device_category", "geo_country"
        kpi_source, kpi_suffix = "shared_scan", None
    else:
        table = table_ref(p.connection.project, p.connection.dataset)
        start, end = p.date_range.start_date.isoformat(), p.date_range.end_date.isoformat()
        variant_col = "params.value.string_value"
        exposure_from = f"{table}, UNNEST(event_params) AS params"
        exposure_where = [suffix_filter(start, end), "params.key = event_parameter_key"]
        device_src, country_src = "device.category", "geo.country"
        kpi_source, kpi_suffix = table, suffix_filter(start, end, alias="e")

    if p.match_strategy == MatchStrategy.LIKE:
        prefixes = " OR ".join(
            f"{variant_col} LIKE '%{_esc(exp.prefix)}%'" for exp in p.experiments)
        exposure_where.append(f"({prefixes})")
    else:
        in_clause = ", ".join(
            f"NULLIF('{_esc(v.string)}', '')" for exp in p.experiments for v in exp.variants if v.string
        )
        exposure_where.append(f"{variant_col} IN ({in_clause})")

    def seen(variant_string: str) -> str:
        if p.match_strategy == MatchStrategy.LIKE:
            return f"EXISTS (SELECT 1 FROM UNNEST(seen_variants) AS sv WHERE sv LIKE '%{_esc(variant_string)}%')"
        return f"'{_esc(variant_string)}' IN UNNEST(seen_variants)"

    concat_cases = []
    for exp in p.experiments:
        a_str = next((v.string for v in exp.variants if v.label == "A"), "")
        b_str = next((v.string for v in exp.variants if v.label == "B"), "")
        concat_cases.append(
            f"      CASE\n"
            f"        WHEN '{_esc(a_str)}' = '' AND '{_esc(b_str)}' = '' THEN ''\n"
            f"        WHEN {seen(a_str)} THEN 'A'\n"
            f"        WHEN {seen(b_str)} THEN 'B'\n"
            f"        ELSE '_'\n"
            f"      END"
        )
    concat_block = ",\n".join(concat_cases)

    # Device/country of each user's first exposure to ANY of the experiments --
    # same pre-treatment rule as the single-experiment builders (_exposure_segment),
    # but variant_data aggregates per user here, so the first exposure is
    # picked with an ordered ARRAY_AGG rather than ROW_NUMBER.
    seg_conditions = segment_conditions(
        p.device_filter.value,
        p.country_filter,
        device_col="first_exposure.device_category",
        country_col="first_exposure.country",
    )
    extra_variant_cols = ""
    classified_where = ""
    if seg_conditions:
        extra_variant_cols += (
            f",\n    ARRAY_AGG(STRUCT({device_src} AS device_category, {country_src} AS country) "
            "ORDER BY event_timestamp LIMIT 1)[OFFSET(0)] AS first_exposure"
        )
        classified_where = "\n  WHERE " + "\n    AND ".join(seg_conditions)
    if p.post_exposure_filter:
        extra_variant_cols += ",\n    MIN(event_timestamp) AS first_exposure_timestamp"

    select_cols = ["  experience_variant_label",
        "  COUNT(DISTINCT variant_user_pseudo_id) AS total_users"]
    ecommerce_cte = ""
    ecommerce_join = ""
    if p.kpi_transactions:
        # One row per user: transaction_id is that user's distinct-transaction
        # count, summed per label below.
        if shared:
            rev, txn = "e.purchase_revenue", "e.transaction_id"
        else:
            rev, txn, _ = revenue_exprs(
                p.revenue_source.value, p.revenue_param, alias="e")
        where = [kpi_suffix] if kpi_suffix else []
        where.append(f"e.event_name = '{_esc(p.revenue_event)}'")
        vd_join = ""
        if p.post_exposure_filter:
            vd_join = "\n  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id"
            where.append("e.event_timestamp >= vd.first_exposure_timestamp")
        where_sql = "\n    AND ".join(where)
        ecommerce_cte = f"""
ecommerce_data AS (
  SELECT
    e.user_pseudo_id AS ecommerce_user_pseudo_id,
    SUM({rev})          AS purchase_revenue,
    COUNT(DISTINCT {txn}) AS transaction_id
  FROM {kpi_source} e{vd_join}
  WHERE {where_sql}
  GROUP BY e.user_pseudo_id
),
"""
        ecommerce_join = "  LEFT JOIN ecommerce_data ed ON cu.variant_user_pseudo_id = ed.ecommerce_user_pseudo_id\n"
        select_cols += [
            "  COUNT(DISTINCT CASE WHEN ed.transaction_id IS NOT NULL THEN cu.variant_user_pseudo_id END) AS users_with_transaction",
            "  COALESCE(SUM(ed.transaction_id), 0) AS total_transactions",
        ]

    # add_to_cart is a built-in event KPI here, so it gets post-exposure and
    # shared-scan handling from the same code path as custom_kpis.
    kpis = [_kpis.Kpi("add_to_cart_data", "added_to_cart", "add_to_cart",
                      "add_to_cart")] if p.kpi_add_to_cart else []
    kpis += _kpis.resolved_kpis(p)
    kpi_ctes, kpi_joins, _ = _kpis.kpi_ctes(
        kpis,
        kpi_source,
        suffix=kpi_suffix,
        post_exposure=p.post_exposure_filter,
        shared_scan=shared,
        join_col="cu.variant_user_pseudo_id",
    )
    select_cols += [
        f"  COUNT(DISTINCT CASE WHEN k{i}.kpi_user_pseudo_id IS NOT NULL THEN cu.variant_user_pseudo_id END) AS {k.out}"
        for i, k in enumerate(kpis)
    ]
    select_block = ",\n".join(select_cols)
    exposure_where_sql = "\n    AND ".join(exposure_where)

    return f"""
variant_data AS (
  SELECT
    user_pseudo_id AS variant_user_pseudo_id,
    ARRAY_AGG(DISTINCT {variant_col}) AS seen_variants{extra_variant_cols}
  FROM {exposure_from}
  WHERE {exposure_where_sql}
  GROUP BY user_pseudo_id
),

classified_users AS (
  SELECT
    variant_user_pseudo_id,
    CONCAT(
{concat_block}
    ) AS experience_variant_label
  FROM variant_data{classified_where}
),
{ecommerce_cte}{kpi_ctes}
aggregated_data AS (
  SELECT
{select_block}
  FROM classified_users cu
{ecommerce_join}{kpi_joins}  WHERE experience_variant_label != ''
  GROUP BY experience_variant_label
)

SELECT * FROM aggregated_data
ORDER BY experience_variant_label"""


def build_interaction(p: InteractionExtractionParams, limit: int = 0) -> str:
    limit_clause = f"\nLIMIT {limit}" if limit else ""
    return f"""-- Interaction export — {len(p.experiments)} experiment(s)
DECLARE start_date          STRING DEFAULT '{p.date_range.start_date.isoformat()}';
DECLARE end_date            STRING DEFAULT '{p.date_range.end_date.isoformat()}';
DECLARE event_parameter_key STRING DEFAULT '{_esc(p.param_key)}';

WITH{_interaction_cte_chain(p, shared=False)}{limit_clause};
"""


def build_interaction_from_shared_scan(p: InteractionExtractionParams) -> str:
    """
    Same output as build_interaction, but every CTE reads FROM shared_scan --
    one pass over events_* instead of one per CTE. Returns the CTE chain
    WITHOUT a leading WITH or trailing semicolon; wrap it with
    build_experiment_single_output_sql (see DataEngine.extract_interaction).
    """
    return _interaction_cte_chain(p, shared=True)
