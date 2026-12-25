"""
Deterministic fingerprint of the data an analysis read (roadmap item A5).

``input_hash`` reduces an input to one table of float64 values plus a small
JSON header, and returns the SHA-256 of those bytes as 64 lowercase hex
digits. Variant labels and column names never enter it: arms become their
index in the engine's arm order (control first), and columns become fixed
roles. Renaming a variant or a column therefore leaves the hash unchanged;
changing a value, or which arm is the control, changes it.

Canonical form (format 1, documented in docs/stability.md):

1. Columns in the order the caller gives them. Numbers and booleans become
   float64. Arm and test columns hold codes without their labels. Other
   category columns (``segment``) hold the code of each value in the sorted
   list of their distinct values (as strings), and that list goes in the
   header.
2. Row-level data are sorted lexicographically (no FOE result depends on row
   order); aggregated inputs keep their row order (one row per arm).
3. Every NaN becomes the one canonical NaN, -0.0 becomes 0.0. Missing values
   are kept: the hash describes what came in, before any rows are dropped.
4. Bytes: the header as UTF-8 JSON with sorted keys and no whitespace, one
   zero byte, then the table in row-major little-endian float64.
"""

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

HASH_FORMAT = 1


class Column:
    """One column of the canonical table: a role, float64 values, and the
    category list for segment columns."""

    __slots__ = ("role", "values", "categories")

    def __init__(
        self, role: str, values: Any, categories: Optional[List[str]] = None
    ):
        self.role = role
        self.values = np.asarray(values, dtype=np.float64).reshape(-1)
        self.categories = categories

    def header(self) -> Dict[str, Any]:
        entry: Dict[str, Any] = {"role": self.role}
        if self.categories is not None:
            entry["categories"] = self.categories
        return entry


def numeric(role: str, values: Any) -> Column:
    """A numeric (or boolean) column. Values that are not numbers count as
    missing (NaN), as the engines read them."""
    series = pd.Series(values)
    if series.dtype == bool:
        series = series.astype(float)
    return Column(role, pd.to_numeric(series, errors="coerce").astype(float))


def coded(role: str, values: Any, order: Sequence[Any]) -> Column:
    """An arm or test column: each value's position in ``order`` (labels
    themselves are excluded). Values not in ``order`` are coded NaN."""
    position = {v: i for i, v in enumerate(order)}
    codes = [position.get(v, np.nan) for v in pd.Series(values).tolist()]
    return Column(role, codes)


def text_labels(values: Any) -> List[Optional[str]]:
    """Each value as a string; missing values as None."""
    return [None if pd.isna(v) else str(v) for v in pd.Series(values).tolist()]


def segment(values: Any) -> Column:
    """A category column whose values are data (an SRM segment dimension)."""
    series = pd.Series(values)
    present = series.notna()
    as_text = series[present].astype(str)
    categories = sorted(set(as_text))
    position = {v: i for i, v in enumerate(categories)}
    codes = np.full(len(series), np.nan)
    codes[present.to_numpy()] = [position[v] for v in as_text]
    return Column("segment", codes, categories)


def input_hash(columns: Sequence[Column], sort_rows: bool) -> str:
    """
    SHA-256 of the canonical form of ``columns`` (all the same length).

    Args:
        columns:   The table's columns, in their fixed order.
        sort_rows: True for row-level data, False when each row is an arm.
    """
    lengths = {len(c.values) for c in columns}
    if len(lengths) > 1:
        raise ValueError(f"Columns differ in length: {sorted(lengths)}.")
    n = lengths.pop() if lengths else 0
    table = np.column_stack([c.values for c in columns]
                            ) if columns else np.empty((0, 0))
    table = table + 0.0  # -0.0 -> 0.0
    table[np.isnan(table)] = np.nan  # one NaN bit pattern
    if sort_rows and n > 1:
        table = table[np.lexsort(table.T[::-1])]
    header = {
        "columns": [c.header() for c in columns],
        "format": HASH_FORMAT,
        "rows": n,
        "sorted": bool(sort_rows),
    }
    digest = hashlib.sha256()
    digest.update(
        json.dumps(header, sort_keys=True, separators=(
            ",", ":"), ensure_ascii=True).encode("utf-8")
    )
    digest.update(b"\x00")
    digest.update(np.ascontiguousarray(table, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def arm_counts_hash(visitors: Sequence[int], conversions: Sequence[int]) -> str:
    """Hash of an aggregated binary-outcome input: one row per arm."""
    return input_hash(
        [numeric("visitors", visitors), numeric("conversions", conversions)],
        sort_rows=False,
    )


__all__ = ["HASH_FORMAT", "arm_counts_hash", "input_hash"]
