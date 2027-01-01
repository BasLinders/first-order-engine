"""
Covariates of Lin's adjustment (roadmap B5/C3.1, docs/dev/derivations/regression-adjustment.md):
the covariate matrix with missingness indicators (section 6), and the two gating checks, covariate
imbalance and leakage (section 7).
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from foe.core.models import RiskFlag
from foe.core.validators import check_float_range
from foe.stats.distributions import chi2

IMBALANCE_ALPHA = 0.001
LEAKAGE_R2 = 0.99


def check_covariates(df: pd.DataFrame, names: List[str], target_kpi: str, argument: str) -> None:
    """Refuses an empty list, a repeated column, the outcome among the covariates, and values
    outside the range of floats."""
    if not names:
        raise ValueError(f"{argument} names no covariate.")
    if len(set(names)) != len(names):
        raise ValueError(f"{argument} names a column twice: {names}.")
    if target_kpi in names:
        raise ValueError(f"the outcome '{target_kpi}' is also given as a covariate.")
    for name in [target_kpi] + names:
        check_float_range(pd.to_numeric(df[name], errors="coerce"), name)


def equals_outcome(d: pd.DataFrame, names: List[str], target_kpi: str, arm_ids, arms) -> bool:
    """Whether some covariate equals the outcome on every row of an arm."""
    target = d[target_kpi].to_numpy(dtype=float)
    for name in names:
        covariate = pd.to_numeric(d[name], errors="coerce").to_numpy(dtype=float)
        for a in arms:
            rows = arm_ids == a
            if rows.any() and np.array_equal(covariate[rows], target[rows]):
                return True
    return False


def covariate_columns(df: pd.DataFrame, d: pd.DataFrame, names: List[str],
                      fit_rows: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """The centred covariate matrix of the rows used and its column labels. A column with
    missing values among the rows used (missing="indicator") is filled with 0 and followed by
    its indicator; an indicator equal to an earlier one is left out (Zhao & Ding, section 3.4)."""
    cols, labels, indicators = [], [], []
    for name in names:
        raw = pd.to_numeric(df[name], errors="coerce")
        values = raw[fit_rows].to_numpy(dtype=float)
        gap = np.isnan(values)
        if not gap.any():
            cols.append(values - float(raw.mean()))
            labels.append(name)
            continue
        filled = np.where(gap, 0.0, values)
        cols.append(filled - filled.mean())
        labels.append(name)
        flag = gap.astype(float)
        if not any(np.array_equal(flag, other) for other in indicators):
            indicators.append(flag)
            cols.append(flag - flag.mean())
            labels.append(f"{name} missing")
    x = np.column_stack(cols) if cols else np.empty((len(d), 0))
    return x, labels


def covariate_flags(x, y, arm_ids, baseline, challengers, names, d, target_kpi, model, k, p):
    """covariate_imbalance and covariate_leakage_suspected (regression-adjustment.md section 7),
    and the imbalance check's p-value."""
    arms = [baseline] + [c for c in challengers if (arm_ids == c).any()]
    imbalance_p = covariate_imbalance_p(x, arm_ids, arms) if (arm_ids == baseline).any() else None
    leak = equals_outcome(d, names, target_kpi, arm_ids, arms)
    ctrl = arm_ids == baseline
    if ctrl.sum() > p + 1:
        yc = y[ctrl]
        total = float(((yc - yc.mean()) ** 2).sum())
        resid = model.resid[ctrl]
        if total > 0 and 1.0 - float((resid**2).sum()) / total >= LEAKAGE_R2:
            leak = True
    return {
        "imbalance_p": imbalance_p,
        RiskFlag.COVARIATE_IMBALANCE: imbalance_p is not None and imbalance_p < IMBALANCE_ALPHA,
        RiskFlag.COVARIATE_LEAKAGE_SUSPECTED: leak,
    }


def covariate_imbalance_p(x: np.ndarray, arm_ids: np.ndarray, arms: list) -> Optional[float]:
    """Mahalanobis distance of each challenger's covariate means from the control's, stacked,
    with the covariance of all rows (Morgan & Rubin 2012, eqs. (5)-(6)):
    M = d' (C kron S)^+ d, C = diag(1/n_j) + 1/n_0, chi-square with rank(S) * k degrees of
    freedom. None with one arm or no covariate variation."""
    if len(arms) < 2 or len(x) < 2:
        return None
    s = np.atleast_2d(np.cov(x, rowvar=False))
    scale = np.sqrt(np.diag(s))
    ok = scale > 1e-12 * (scale.max() if scale.size else 0.0)
    if not ok.any():
        return None
    s = s[np.ix_(ok, ok)] / np.outer(scale[ok], scale[ok])
    xs = x[:, ok] / scale[ok]
    rank = int(np.linalg.matrix_rank(s, hermitian=True))
    s_inv = np.linalg.pinv(s, hermitian=True)
    n = np.array([(arm_ids == a).sum() for a in arms], dtype=float)
    means = np.array([xs[arm_ids == a].mean(axis=0) for a in arms])
    diffs = means[1:] - means[0]
    c = np.diag(1.0 / n[1:]) + 1.0 / n[0]
    c_inv = np.linalg.inv(c)
    stat = float(np.einsum("ij,ip,pq,jq->", c_inv, diffs, s_inv, diffs))
    return float(chi2.sf(stat, rank * (len(arms) - 1)))


__all__ = ["IMBALANCE_ALPHA", "LEAKAGE_R2", "check_covariates", "covariate_columns",
           "covariate_flags", "covariate_imbalance_p", "equals_outcome"]
