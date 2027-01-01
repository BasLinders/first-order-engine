"""
foe/data/sql/kpis.py

Event-defined KPIs: the SQL side of the KPI mapping step. A KpiEvent
(foe.core.models) maps a GA4 event -- optionally narrowed by one
event_params condition -- to a named KPI; this module turns those, plus the
legacy kpi_login/kpi_create_account/kpi_ideal toggles, into SQL: the row
condition, and per-user CTEs + joins for the experiment builders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from foe.core.models import KpiEvent, MatchStrategy
from .ga4 import escape_literal as _esc


@dataclass(frozen=True)
class Kpi:
    """
    One event-defined KPI, as the SQL builders need it: `cte` names its
    per-user CTE, `flag` its per-user 0/1 column, `out` its aggregated output
    column. Built from a KpiEvent (custom_kpis) or from one of the legacy
    kpi_login/kpi_create_account/kpi_ideal toggles, which keep their
    historical CTE and column names so existing outputs don't change.
    """

    cte: str
    flag: str
    out: str
    event_name: str
    param_key: Optional[str] = None
    param_value: Optional[str] = None
    param_match: MatchStrategy = MatchStrategy.LIKE


def resolved_kpis(p) -> List[Kpi]:
    """Every event-defined KPI on `p`, legacy toggles first (their historical order)."""
    kpis = []
    if getattr(p, "kpi_ideal", False):
        kpis.append(Kpi(
            "ideal_users", "paid_with_ideal", "paid_with_ideal",
            "add_payment_info", "payment_type", "iDEAL",
        ))
    if getattr(p, "kpi_login", False):
        kpis.append(Kpi(
            "login_data", "has_logged_in", "login_page_visits",
            "page_view", "page_location", "/customer/account/login",
        ))
    if getattr(p, "kpi_create_account", False):
        kpis.append(Kpi(
            "create_account_data", "has_created_account", "account_creation_page_visits",
            "page_view", "page_location", "/customer/account/register",
        ))
    kpis += [resolved_kpi(k) for k in getattr(p, "custom_kpis", [])]
    return kpis


def kpi_row_condition(k: KpiEvent, alias: str = "") -> str:
    """Boolean SQL for "this raw GA4 event row counts toward KPI k" -- for builders outside this module."""
    return kpi_condition(resolved_kpi(k), alias)


def resolved_kpi(k: KpiEvent) -> Kpi:
    return Kpi(f"{k.column}_users", k.column, k.column, k.event_name, k.param_key, k.param_value, k.param_match)


def _param_match(k: Kpi, value_expr: str) -> str:
    if k.param_match == MatchStrategy.EXACT:
        return f"{value_expr} = '{_esc(k.param_value)}'"
    return f"{value_expr} LIKE '%{_esc(k.param_value)}%'"


def kpi_condition(k: Kpi, alias: str = "", shared_scan: bool = False) -> str:
    """
    Boolean SQL for "this event row counts toward k". On the raw table the
    param condition is an EXISTS over event_params; on shared_scan it reads
    the param's pre-projected ep_<key> column (see build_shared_scan_select).
    """
    a = f"{alias}." if alias else ""
    cond = f"{a}event_name = '{_esc(k.event_name)}'"
    if k.param_key:
        if shared_scan:
            cond += f" AND {_param_match(k, f'{a}ep_{k.param_key}')}"
        else:
            cond += (
                f" AND EXISTS (SELECT 1 FROM UNNEST({a}event_params) AS kp WHERE kp.key = "
                f"'{_esc(k.param_key)}' AND {_param_match(k, 'kp.value.string_value')})"
            )
    return cond


def kpi_ctes(
    kpis: List[Kpi],
    source: str,
    suffix: Optional[str] = None,
    post_exposure: bool = False,
    shared_scan: bool = False,
    join_col: str = "vd.variant_user_pseudo_id",
) -> Tuple[str, str, List[str]]:
    """
    (ctes, joins, flag_select_lines) for the users who fired each KPI event.
    `source` is the FROM target (a table ref or 'shared_scan'); `suffix`
    its _TABLE_SUFFIX filter, aliased to `e` (None for shared_scan). The i-th
    KPI's CTE is joined as k<i> on `join_col`. With
    post_exposure, only events at/after the user's first exposure count --
    the same rule the built-in KPIs use.
    """
    ctes, joins, flags = "", "", []
    for i, k in enumerate(kpis):
        where = []
        if suffix:
            where.append(suffix)
        where.append(kpi_condition(k, "e", shared_scan))
        if not shared_scan:
            where.append("e.user_pseudo_id IS NOT NULL")
        vd_join = ""
        if post_exposure:
            vd_join = "\n  INNER JOIN variant_data vd ON e.user_pseudo_id = vd.variant_user_pseudo_id"
            where.append("e.event_timestamp >= vd.first_exposure_timestamp")
        where_sql = "\n    AND ".join(where)
        ctes += f"""
{k.cte} AS (
  SELECT DISTINCT e.user_pseudo_id AS kpi_user_pseudo_id
  FROM {source} e{vd_join}
  WHERE {where_sql}
),
"""
        joins += f"  LEFT JOIN {k.cte} k{i} ON {join_col} = k{i}.kpi_user_pseudo_id\n"
        flags.append(
            f"CASE WHEN k{i}.kpi_user_pseudo_id IS NOT NULL THEN 1 ELSE 0 END AS {k.flag}")
    return ctes, joins, flags
