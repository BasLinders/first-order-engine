"""
foe/data/sql/ga4.py

Shared primitives for building SQL against a GA4 BigQuery export
(`events_*` wildcard tables). Every extraction module in foe.data.sql
composes queries from these building blocks plus its own domain logic.

Trust boundary: nothing here is a parameterized query. GA4's `events_*`
wildcard table name and its `_TABLE_SUFFIX` pseudo-column can't be bound
as query parameters in the standard BigQuery client libraries, so this
module composes SQL as plain strings. Two helpers narrow that gap:
`escape_literal` guards against an unescaped quote in a caller-supplied
string (a filter value, a variant string, an event name) breaking out of
its SQL string literal; `validate_identifier` guards column/struct-field
names that get spliced in unquoted, where an unescaped value is a direct
injection surface rather than a broken query.
Callers are still responsible for treating extraction params as
configuration, not raw untrusted end-user input.
"""

from __future__ import annotations

import re
from typing import Tuple

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_TABLE_REF_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
# GCP project IDs: lowercase letters/digits/hyphens (uppercase tolerated here
# too -- some legacy numeric/alias projects deviate slightly). BigQuery
# dataset IDs: letters/digits/underscores only, no hyphens or dots.
_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-]*$")
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def table_ref(project: str, dataset: str) -> str:
    """
    Fully-qualified, backtick-quoted GA4 events_* wildcard table. Validates
    project/dataset against BigQuery's own ID charset -- this is the single
    most-used builder in the package (every extraction query goes through
    it), and project/dataset are spliced in unquoted inside backticks, so a
    stray backtick or quote here is a direct injection surface rather than
    just a broken query.
    """
    if not _PROJECT_ID_RE.match(project):
        raise ValueError(f"project must be a valid GCP project ID -- got {project!r}.")
    if not _DATASET_ID_RE.match(dataset):
        raise ValueError(
            f"dataset must be a valid BigQuery dataset ID (letters, digits, underscore) -- got {dataset!r}.")
    return f"`{project}.{dataset}.events_*`"


def suffix_filter(start: str, end: str, alias: str = "") -> str:
    """
    A _TABLE_SUFFIX BETWEEN clause scoping a wildcard-table scan to
    [start, end] (both 'YYYY-MM-DD'). `alias`, if given, qualifies the
    pseudo-column (e.g. "e" -> "e._TABLE_SUFFIX"); an empty alias leaves it
    bare so a caller can prefix its own alias directly (e.g. "main.{suffix}").
    """
    col = f"{alias}._TABLE_SUFFIX" if alias else "_TABLE_SUFFIX"
    return (
        f"{col} BETWEEN FORMAT_DATE('%Y%m%d', PARSE_DATE('%Y-%m-%d', '{escape_literal(start)}'))\n"
        f"    AND FORMAT_DATE('%Y%m%d', PARSE_DATE('%Y-%m-%d', '{escape_literal(end)}'))"
    )


def escape_literal(value: str) -> str:
    """
    Escapes backslashes, single quotes and line breaks so `value` is safe
    inside a '...' SQL string literal (a quoted literal cannot hold a raw
    line break: the query would not parse).
    """
    return (
        value.replace("\\", "\\\\").replace("'", "\\'")
        .replace("\n", "\\n").replace("\r", "\\r")
    )


def regex_literal(value: str) -> str:
    """
    A quoted SQL string literal holding the regular expression `value`, for
    REGEXP_CONTAINS. A regular literal with escape_literal, not a raw one:
    the literal decodes each doubled backslash to one, so the pattern the
    regex engine sees is `value` unchanged (r'\\d' and '\\\\d' are the same
    pattern), and every quote stays escaped. A raw literal cannot hold every
    value: in r'...' a backslash still pairs with the next character, so a
    value with a backslash before a quote closed the literal early and put
    the rest of the value into the query (C1.4).
    """
    return f"'{escape_literal(value)}'"


def is_all_filter(value: str) -> bool:
    """True when a device/country filter value means "no filter" ('all', any case, or blank)."""
    return value.strip().lower() in ("", "all")


def segment_conditions(
    device_filter: str,
    country_filter: str,
    *,
    device_col: str = "device.category",
    country_col: str = "geo.country",
) -> list:
    """
    SQL boolean conditions (no leading AND) restricting rows to one device
    category and/or one country; an 'all' filter contributes nothing, so
    both at their 'all' default return []. Callers join the result with
    AND into whichever WHERE clause their filter semantics belong to --
    every row of a scan (event-level builders) or a user's first exposure
    (experiment builders).

    device_col/country_col let a caller point at an already-projected
    column (e.g. shared_scan's device_category/geo_country) instead of the
    raw GA4 struct fields. Country matches case-insensitively against
    geo.country, which GA4 fills with English country names
    ('Netherlands', 'United States'), not ISO codes.
    """
    conditions = []
    if not is_all_filter(device_filter):
        conditions.append(
            f"{device_col} = '{escape_literal(device_filter.strip().lower())}'")
    if not is_all_filter(country_filter):
        conditions.append(
            f"LOWER({country_col}) = '{escape_literal(country_filter.strip().lower())}'")
    return conditions


def revenue_exprs(revenue_source: str, revenue_param: str, alias: str = "") -> Tuple[str, str, str]:
    """
    (revenue, transaction_id, item_quantity) expressions for a row of the GA4
    export, per RevenueSource (passed as its string value). `alias` qualifies
    the row (e.g. "e" -> e.ecommerce.purchase_revenue).

    'ecommerce': the ecommerce block, as every builder has always read it.
    'event_param': revenue from a numeric event_params value (whichever of
    double/float/int is set); each event is its own transaction, identified
    by user + timestamp since there is no transaction_id; no item quantity.
    """
    a = f"{alias}." if alias else ""
    if revenue_source == "event_param":
        revenue = (
            "(SELECT COALESCE(rp.value.double_value, rp.value.float_value, CAST(rp.value.int_value AS FLOAT64)) "
            f"FROM UNNEST({a}event_params) AS rp WHERE rp.key = '{escape_literal(revenue_param)}' LIMIT 1)"
        )
        transaction_id = f"CONCAT({a}user_pseudo_id, '-', CAST({a}event_timestamp AS STRING))"
        return revenue, transaction_id, "CAST(NULL AS INT64)"
    return (
        f"{a}ecommerce.purchase_revenue",
        f"{a}ecommerce.transaction_id",
        f"{a}ecommerce.total_item_quantity",
    )


def validate_identifier(value: str, *, field_name: str = "identifier") -> str:
    """
    Validates that `value` is safe to splice into SQL unquoted as a column
    or struct-field reference (e.g. 'device.category'). Raises ValueError
    on anything else -- these values are never wrapped in quotes, so an
    unescaped literal here is a direct SQL-injection surface, not just a
    broken query.
    """
    if not _IDENTIFIER_RE.match(value):
        raise ValueError(
            f"{field_name} must be a valid column/field identifier (letters, digits, "
            f"underscore, dot) -- got {value!r}."
        )
    return value


def validate_table_ref(value: str, *, field_name: str = "table reference") -> str:
    """
    Validates that `value` is safe to splice into SQL unquoted inside a
    backtick-quoted table reference (e.g. 'my-project.my_dataset.my_table').
    Looser than validate_identifier: GCP project IDs commonly contain
    hyphens.
    """
    if not _TABLE_REF_RE.match(value):
        raise ValueError(
            f"{field_name} must look like 'project.dataset.table' (letters, digits, "
            f"underscore, dot, hyphen) -- got {value!r}."
        )
    return value
