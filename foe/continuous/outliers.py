"""Outlier detection and winsorizing (caller-orchestrated helpers)."""

import pandas as pd
import numpy as np

from foe.stats import oneway
from foe.core.models import OutlierDetectionResult


def detect_outliers_ols(
    df: pd.DataFrame,
    kpi: str,
    threshold: float = 3.0,
    group_col: str = "experience_variant_label",
) -> list[bool]:
    r"""
    Flags rows whose internally studentized residual from
    ``kpi ~ C(group_col)`` exceeds ``threshold`` in absolute value.
    Returns a boolean list (JSON serializable) instead of the model.

    Only the residual is used. In this one-way group design a row's
    leverage is exactly \(1 / n_g\) (its variant's size), so leverage and
    DFFITS measure group size rather than how unusual the value is:
    at uneven splits they flag most or all of a small variant. The
    studentized residual already accounts for group size through
    \(\sqrt{1 - h}\).

    Point of interest (fixed in the native rewrite, dependency-reduction
    step 2): the returned list always has one entry per row of ``df``,
    and rows with a missing KPI or group label are never flagged. The
    earlier formula-based version silently dropped those rows, so with any
    NaN present the list came back shorter than ``df`` and no longer lined
    up with its rows. It also built a formula from the column names, which
    failed for names containing spaces or other non-identifier characters.
    Keep the output row-aligned if this is changed.
    """
    if df.empty or len(df[kpi].dropna()) < 3:
        return [False] * len(df)

    r = oneway.studentized_residuals_internal(df[kpi], df[group_col])
    outlier_mask = np.abs(r) > threshold  # nan (incomplete row) -> False
    return outlier_mask.tolist()  # Safe for JSON


def detect_outliers(
    df: pd.DataFrame,
    kpi: str,
    group_col: str = "experience_variant_label",
    threshold: float = 3.0,
    exclude_zeros: bool = True,
    large_n_threshold: int = 10_000,
) -> OutlierDetectionResult:
    """
    Flags unusually extreme KPI values, choosing the method by data size.

    Rows considered: KPI not missing and, with ``exclude_zeros``, not zero.
    Zero rows are non-converting visitors (or not-yet-filtered non-order
    rows), never outliers; including them would skew the mean/std or the
    OLS fit that the real outliers are judged against.

    * More than ``large_n_threshold`` considered rows -> per-variant
      mean +/- threshold * sd (cheap at scale).
    * Otherwise -> |internally studentized residual| > threshold from
      the one-way OLS fit (``detect_outliers_ols``) on the considered
      rows; ``method`` is ``"studentized_residual"``.

    The returned mask is positionally aligned with ``df``; rows not
    considered are always False.
    """
    values = pd.to_numeric(df[kpi], errors="coerce").to_numpy(dtype=float)
    considered = ~np.isnan(values)
    if exclude_zeros:
        considered &= values != 0
    mask = np.zeros(len(df), dtype=bool)
    n_considered = int(considered.sum())

    if n_considered == 0:
        return OutlierDetectionResult(
            mask=mask.tolist(), method="none", n_considered=0, n_outliers=0
        )

    sub = df.loc[considered, [group_col]].copy()
    sub[kpi] = values[considered]

    if n_considered > large_n_threshold:
        method = "per_variant_sd"
        sub_mask = np.zeros(n_considered, dtype=bool)
        for _, idx in sub.groupby(group_col, observed=True).indices.items():
            v = sub[kpi].to_numpy()[idx]
            if v.size < 2:
                continue
            mean_v, sd_v = v.mean(), v.std(ddof=1)
            sub_mask[idx] = (v < mean_v - threshold * sd_v) | (
                v > mean_v + threshold * sd_v
            )
    else:
        method = "studentized_residual"
        sub_mask = np.asarray(
            detect_outliers_ols(
                sub.reset_index(drop=True), kpi, threshold, group_col
            ),
            dtype=bool,
        )

    mask[considered] = sub_mask
    return OutlierDetectionResult(
        mask=mask.tolist(),
        method=method,
        n_considered=n_considered,
        n_outliers=int(mask.sum()),
    )


def winsorize_series(
    series: pd.Series,
    method: str = "Standard Deviation",
    param: float = 3.0,
    exclude_zeros: bool = False,
) -> tuple[list[float], float, float]:
    r"""
    Caps outliers without removing data points. Returns
    (capped values, lower cap, upper cap).

    Methods:
      * "Standard Deviation": \(\text{mean} \pm \text{param} \cdot \text{sd}\).
      * "Percentile": param is the percent trimmed from *each* tail
        (param=1 -> 1st and 99th percentiles).
      * "Central Percentile": param is the central percent *kept*
        (param=95 -> 2.5th and 97.5th percentiles).

    With ``exclude_zeros``, the caps are computed from the non-zero values
    only and only non-zero values are capped, so a positive lower cap
    never lifts a zero (a non-converting visitor) above zero.
    """
    series = pd.Series(series)
    basis_mask = series.notna()
    if exclude_zeros:
        basis_mask &= series != 0
    basis = series[basis_mask]
    if basis.empty:
        return series.tolist(), 0.0, 0.0

    if method == "Standard Deviation":
        mean_val = basis.mean()
        std_val = basis.std()
        lower = mean_val - (param * std_val)
        upper = mean_val + (param * std_val)
    elif method == "Central Percentile":
        if not 0.0 < param <= 100.0:
            raise ValueError(
                "Central Percentile expects the percent of data kept, in (0, 100]."
            )
        tail = (100.0 - param) / 2.0
        lower, upper = np.percentile(basis, [tail, 100.0 - tail])
    else:  # "Percentile" (e.g., param=1 means 1st and 99th percentile)
        lower_p = param
        upper_p = 100.0 - param
        lower, upper = np.percentile(basis, [lower_p, upper_p])

    clipped = series.copy()
    clipped[basis_mask] = basis.clip(lower, upper)
    return clipped.tolist(), float(lower), float(upper)
