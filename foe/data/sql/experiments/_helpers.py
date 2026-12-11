"""Private helpers shared by the experiment SQL builders."""

from __future__ import annotations

from typing import Optional, Tuple

from foe.core.models import (
    ExperimentDefinition,
    MatchStrategy,
    UserFilterType,
)
from ..ga4 import (
    escape_literal,
    escape_raw_string_literal,
    is_all_filter,
    segment_conditions,
)

_esc = escape_literal
_esc_re = escape_raw_string_literal


def _user_filter_cte(
    filter_type: Optional[UserFilterType], filter_value: str, table: str, suffix: str
) -> str:
    """
    The `filtered_users` CTE (no trailing comma) for builders that scan the
    raw events table, or "" when no filter is set. CONTAINS/REGEX keep users
    with a matching page_view page_location; EVENT keeps users who fired the
    named event at least once in the date range.
    """
    if not (filter_type and filter_value):
        return ""
    if filter_type == UserFilterType.EVENT:
        return f"""filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}
  WHERE {suffix}
    AND event_name = '{_esc(filter_value)}'
)"""
    if filter_type == UserFilterType.REGEX:
        page_condition = (
            "AND REGEXP_CONTAINS(params.value.string_value, "
            f"r'{_esc_re(filter_value)}')"
        )
    else:
        page_condition = f"AND params.value.string_value LIKE '%{_esc(filter_value)}%'"
    return f"""filtered_users AS (
  SELECT DISTINCT user_pseudo_id
  FROM {table}, UNNEST(event_params) AS params
  WHERE {suffix}
    AND event_name = 'page_view'
    AND params.key = 'page_location'
    {page_condition}
)"""


def _exposure_segment(
    device_filter: str,
    country_filter: str,
    device_src: Optional[str],
    country_src: str,
) -> Tuple[str, str]:
    """
    Device/country filter for an experiment, evaluated on each user's FIRST
    exposure. Returns (select_cols, where_filter): select_cols carries the
    exposure row's device/country into user_initial_exposure (each line
    ending in a comma, "" when unneeded); where_filter ("\n    AND ..." lines)
    goes on the `rn = 1` pick. Both are "" when both filters are 'all'.

    Filtering after rn = 1 -- not on the exposure rows before ranking --
    keeps the segment a pre-treatment user attribute: a user first exposed
    on desktop is a desktop user, even if a later exposure was on mobile.
    Every KPI the user goes on to fire still counts, whatever device or
    country it came from; filtering the KPI events themselves would drop
    cross-device conversions and bias conversion rates down.

    device_src=None means the caller handles device itself (continuous's
    primary-device rule), so only country is applied.
    """
    use_device = device_src is not None and not is_all_filter(device_filter)
    use_country = not is_all_filter(country_filter)
    cols = ""
    if use_device:
        cols += f"{device_src} AS exposure_device,\n    "
    if use_country:
        cols += f"{country_src} AS exposure_country,\n    "
    conditions = segment_conditions(
        device_filter if use_device else "all",
        country_filter,
        device_col="exposure_device",
        country_col="exposure_country",
    )
    return cols, "".join(f"\n    AND {c}" for c in conditions)


def _variant_case_block(
    exp: ExperimentDefinition, strategy: MatchStrategy, source_col: str = "params.value.string_value"
) -> str:
    """Builds the CASE WHEN block mapping variant strings to labels."""
    lines = []
    for v in exp.variants:
        if strategy == MatchStrategy.EXACT:
            lines.append(
                f"      WHEN {source_col} = '{_esc(v.string)}' THEN '{_esc(v.label)}'")
        else:
            lines.append(
                f"      WHEN {source_col} LIKE '%{_esc(v.string)}%' THEN '{_esc(v.label)}'")
    return "\n".join(lines)
