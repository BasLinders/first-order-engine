"""Auto-detect probes: variants, event names, KPIs."""

from __future__ import annotations

from ..ga4 import (
    suffix_filter,
    table_ref,
)
from ._helpers import _esc


def build_autodetect_variants_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    param_key: str,
    prefix: str,
) -> str:
    table = table_ref(project, dataset)
    suffix = suffix_filter(start_date, end_date)
    return f"""
SELECT DISTINCT params.value.string_value AS variant_string
FROM {table}, UNNEST(event_params) AS params
WHERE {suffix}
  AND params.key = '{_esc(param_key)}'
  AND params.value.string_value LIKE '%{_esc(prefix)}%'
  AND params.value.string_value IS NOT NULL
ORDER BY variant_string
LIMIT 500;
"""


def build_autodetect_event_names_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
    limit: int = 100,
) -> str:
    """
    Distinct event_name values in the date range, most frequent first --
    used to let a caller pick an event to filter users on, rather than
    guessing a name blind. event_name is a flat top-level column (not a
    nested event_params entry), so this reads far less per day than the
    variants probe's event_params scan; DataEngine.autodetect_event_names
    still narrows the range to a short recent window before calling it.
    """
    table = table_ref(project, dataset)
    suffix = suffix_filter(start_date, end_date)
    return f"""
SELECT event_name, COUNT(*) AS event_count
FROM {table}
WHERE {suffix}
GROUP BY event_name
ORDER BY event_count DESC
LIMIT {limit};
"""


def build_autodetect_kpi_query(
    project: str,
    dataset: str,
    start_date: str,
    end_date: str,
) -> str:
    table = table_ref(project, dataset)
    suffix = suffix_filter(start_date, end_date)
    return f"""
SELECT DISTINCT event_name
FROM {table}
WHERE {suffix}
  AND event_name IN ('purchase', 'add_to_cart', 'add_payment_info', 'page_view')
ORDER BY event_name
LIMIT 50;
"""
