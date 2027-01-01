"""Users per combination of an experiment's variants (roadmap item A8)."""

from __future__ import annotations

from foe.core.models import (
    MatchStrategy,
    UnitExtractionParams,
)
from ..ga4 import (
    suffix_filter,
    table_ref,
)
from ._helpers import _esc, _exposure_segment, _user_filter_cte, _variant_case_block


def build_variants_seen(p: UnitExtractionParams) -> str:
    """
    One row per combination of variants that some user was exposed to: ``variants``, the labels as
    a JSON array in alphabetical order, and ``units``, the users exposed to exactly these. Neither
    column is specific to GA4: a query for another source returns the same two.
    """
    table = table_ref(p.connection.project, p.connection.dataset)
    suffix = suffix_filter(p.date_range.start_date.isoformat(),
                           p.date_range.end_date.isoformat())
    exp = p.experiments[0]
    if p.match_strategy == MatchStrategy.LIKE:
        exp_filter = f"AND params.value.string_value LIKE '%{_esc(exp.prefix)}%'"
    else:
        strings = ", ".join(f"'{_esc(v.string)}'" for v in exp.variants)
        exp_filter = f"AND params.value.string_value IN ({strings})"
    case_block = _variant_case_block(exp, p.match_strategy)
    # Like the exports, a segment is that of the user's first exposure.
    seg_cols, seg_filter = _exposure_segment(
        p.device_filter.value, p.country_filter, "device.category", "geo.country"
    )
    filter_cte = _user_filter_cte(p.filter_type, p.filter_value, table, suffix)
    filter_block = f"{filter_cte},\n\n" if filter_cte else ""
    filter_join = "  INNER JOIN filtered_users USING (user_pseudo_id)\n" if filter_cte else ""

    return f"""-- Users per combination of variants
WITH
{filter_block}exposures AS (
  SELECT
    user_pseudo_id,
    {seg_cols}CASE
{case_block}
    END AS variant_label,
    ROW_NUMBER() OVER (PARTITION BY user_pseudo_id ORDER BY event_timestamp ASC) AS rn
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND params.key = '{_esc(p.param_key)}'
    AND user_pseudo_id IS NOT NULL
    {exp_filter}
),

users AS (
  SELECT
    user_pseudo_id,
    TO_JSON_STRING(ARRAY_AGG(DISTINCT variant_label IGNORE NULLS ORDER BY variant_label)) AS variants
  FROM exposures
{filter_join}  GROUP BY user_pseudo_id
  HAVING COUNT(variant_label) > 0
    AND COUNTIF(rn = 1{seg_filter}) > 0
)

SELECT
  variants,
  COUNT(*) AS units
FROM users
GROUP BY variants
ORDER BY units DESC;
"""
