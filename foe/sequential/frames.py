"""
The cumulative data of a sequential test, one frame per challenger: shared by the mixture
sequential test (``SequentialEngine``) and the group-sequential test (``GSDEngine``), for
conversion counts and for the sums of a mean or a ratio metric.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from foe.core.input_hash import Column, input_hash, numeric


# Inherit from str to ensure clean JSON serialization over APIs
class TestType(str, Enum):
    ONE_SAMPLE = "one_sample"
    MULTI_SAMPLE = "multi_sample"


COUNT_COLUMNS = ("visitors", "conversions")


def challenger_frames(
    df: pd.DataFrame,
    test_type: "TestType",
    control_group_name: str,
    baseline_cr: Optional[float],
    columns: Sequence[str] = COUNT_COLUMNS,
) -> List[Tuple[Any, pd.DataFrame]]:
    """
    The cumulative ``columns`` of each challenger, one row per date in date order: columns
    measurement_date, the ``columns`` and, in a two-sample test, the control's as
    ``control_<column>`` (dates the challenger or control has not reached yet are filled
    forward, then with 0). Challengers in order of first appearance.

    Raises:
        ValueError: If df is empty, a two-sample df has no control rows, or a one-sample
            test has no baseline_cr.
    """
    if df.empty:
        raise ValueError("df is empty: a trajectory needs at least one date.")
    test_type = TestType(test_type)
    if test_type == TestType.ONE_SAMPLE and baseline_cr is None:
        raise ValueError("baseline_cr must be provided for One-Sample tests.")
    columns = list(columns)
    df = df.groupby(["variant_name", "measurement_date"]).last().reset_index()
    df = df.sort_values("measurement_date", kind="stable")
    variants = [v for v in df["variant_name"].unique() if v != control_group_name]
    if not variants:
        raise ValueError("df has no challenger: every row is the control.")

    frames = []
    if test_type == TestType.MULTI_SAMPLE:
        if control_group_name not in df["variant_name"].values:
            raise ValueError(
                f"Control {control_group_name!r} not found in variant_name."
            )
        ctrl = df[df["variant_name"] == control_group_name].set_index(
            "measurement_date")
        ctrl = ctrl[columns].rename(columns={c: f"control_{c}" for c in columns})
        for variant in variants:
            var = df[df["variant_name"] == variant].set_index("measurement_date")
            merged = var[columns].join(ctrl, how="outer")
            merged = merged.sort_index().ffill().fillna(0).reset_index()
            frames.append((variant, merged))
    else:
        for variant in variants:
            merged = df[df["variant_name"] == variant][
                ["measurement_date"] + columns
            ].reset_index(drop=True)
            frames.append((variant, merged))
    return frames


def trajectory_hash(
    frames: List[Tuple[Any, pd.DataFrame]], columns: Sequence[str] = COUNT_COLUMNS
) -> str:
    """
    input_hash of a trajectory call: one row per challenger and look (challenger index,
    look index, the cumulative ``columns`` and the control's), in challenger and date order.
    Labels and dates are excluded; their order is kept. A column a frame lacks (the control's
    in a one-sample test) is hashed as missing.
    """
    names = list(columns) + [f"control_{c}" for c in columns]
    arm, look = [], []
    values: Dict[str, List[float]] = {c: [] for c in names}
    for k, (_, frame) in enumerate(frames):
        arm += [k] * len(frame)
        look += list(range(len(frame)))
        for c in names:
            values[c] += (frame[c].tolist() if c in frame else [np.nan] * len(frame))
    hashed: List[Column] = [numeric("arm", arm), numeric("look", look)]
    hashed += [numeric(c, values[c]) for c in names]
    return input_hash(hashed, sort_rows=False)


def look_counts(
    frame: pd.DataFrame, columns: Sequence[str] = COUNT_COLUMNS
) -> List[Dict[str, Any]]:
    """The date and cumulative ``columns`` (with the control's, if any) of each row, as look
    fields."""
    names = list(columns)
    if f"control_{names[0]}" in frame:
        names += [f"control_{c}" for c in columns]
    return [
        {"measurement_date": row["measurement_date"], **{c: row[c] for c in names}}
        for row in frame.to_dict("records")
    ]


__all__ = ["COUNT_COLUMNS", "TestType",
    "challenger_frames", "look_counts", "trajectory_hash"]
