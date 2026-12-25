"""
Sequential tests of a mean or ratio metric from cumulative sums (roadmap item B2): the mixture
sequential test (mSPRT) and the group-sequential test with a plug-in variance, Welch's s²/n per
arm for a mean per unit, the delta-method variance of B1 for a ratio of totals, and Lin's
interacted estimator with the population term for a mean adjusted for a pre-period covariate.
The variance is not pooled: under H0 the means are equal but the spreads need not be.

The engines' public methods (``SequentialEngine.process_mean_trajectory``,
``GSDEngine.process_mean_trajectory``) call the functions here. Derivation and evidence:
docs/dev/derivations/sequential-means.md, sections 2-5 and 8.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from foe.core.models.common import AlternativeHypothesis
from foe.core.models.flags import RiskFlag
from foe.core.models.sequential_options import GSDSpendingMethod, MetricKind
from foe.core.models.settings import Correction, echo
from foe.core.models.trajectory import (
    GroupSequentialMeanLook,
    GroupSequentialMeanTrajectory,
    SequentialMeanLook,
    SequentialMeanTrajectory,
)
from foe.sequential.frames import TestType, challenger_frames, look_counts, trajectory_hash
from foe.sequential.inference import running_intersection
from foe.stats.adjusted_mean import adjusted_means
from foe.stats.distributions import norm
from foe.stats.mixture_sequential import mixture_intervals_plugin, mixture_llr
from foe.stats.ratio import fieller_interval
from foe.stats.ratio_metric import ratio_estimates

MEAN_COLUMNS = ("units", "sum", "sum_sq")
RATIO_COLUMNS = ("sum_denominator", "sum_denominator_sq", "sum_cross")
COVARIATE_COLUMNS = ("sum_covariate", "sum_covariate_sq", "sum_covariate_cross")


@dataclass(frozen=True)
class MeanLooks:
    """Each look's estimates and variances for one challenger against the control."""

    estimate: np.ndarray  # nan when not defined
    control_estimate: np.ndarray
    variance_var: np.ndarray  # nan with fewer than 2 units or no denominator
    variance_ctrl: np.ndarray
    observed_diff: np.ndarray  # 0 when either estimate is not defined
    variance: np.ndarray  # nan when either arm's variance is not defined
    covariance: np.ndarray  # of the two estimates: 0 but for an adjusted mean

    @property
    def informative(self) -> np.ndarray:
        """Looks with a positive, finite variance: the only ones that can cross."""
        return np.isfinite(self.variance) & (self.variance > 0)


def metric_frames(
    df: pd.DataFrame, control_group_name: str
) -> Tuple[MetricKind, Tuple[str, ...], List[Tuple[Any, pd.DataFrame]]]:
    """
    The metric kind, its sum columns and each challenger's frame (``challenger_frames``):
    a ratio when df has the three denominator columns, an adjusted mean when it has the three
    covariate columns, a mean per unit when it has neither.

    Raises:
        ValueError: If a column is missing, only some denominator or covariate columns are
            given, both sets are given, units are not whole numbers >= 0, or units decrease
            between dates in an arm.
    """
    missing = sorted({"measurement_date", "variant_name",
                     *MEAN_COLUMNS} - set(df.columns))
    if missing:
        raise ValueError(
            f"df lacks the columns {missing}; see process_mean_trajectory.")
    given = [c for c in RATIO_COLUMNS if c in df.columns]
    if given and len(given) < len(RATIO_COLUMNS):
        raise ValueError(
            f"A ratio metric needs all of {list(RATIO_COLUMNS)}; df has only {given}."
        )
    covariate = [c for c in COVARIATE_COLUMNS if c in df.columns]
    if covariate and len(covariate) < len(COVARIATE_COLUMNS):
        raise ValueError(
            f"A covariate needs all of {list(COVARIATE_COLUMNS)}; df has only {covariate}."
        )
    if given and covariate:
        raise ValueError(
            "A ratio metric with a covariate is not supported: give either the denominator "
            "or the covariate columns."
        )
    if given:
        kind, columns = MetricKind.RATIO, MEAN_COLUMNS + RATIO_COLUMNS
    elif covariate:
        kind, columns = MetricKind.ADJUSTED_MEAN, MEAN_COLUMNS + COVARIATE_COLUMNS
    else:
        kind, columns = MetricKind.MEAN, MEAN_COLUMNS
    units = df["units"].to_numpy(dtype=float)
    if not (np.all(np.isfinite(units)) and np.all(units >= 0) and np.all(units == np.round(units))):
        raise ValueError("units must be whole numbers >= 0.")
    frames = challenger_frames(df, TestType.MULTI_SAMPLE,
                               control_group_name, None, columns)
    for _, frame in frames:
        for col in ("units", "control_units"):
            if np.any(np.diff(frame[col].to_numpy(dtype=float)) < 0):
                raise ValueError(
                    "Cumulative units decrease between dates; the sums must be cumulative."
                )
    return kind, columns, frames


def _arm(frame: pd.DataFrame, prefix: str, kind: MetricKind):
    k = frame[prefix + "units"].to_numpy(dtype=float)
    s = frame[prefix + "sum"].to_numpy(dtype=float)
    ss = frame[prefix + "sum_sq"].to_numpy(dtype=float)
    if kind == MetricKind.RATIO:
        n, nn, sn = (frame[prefix + c].to_numpy(dtype=float) for c in RATIO_COLUMNS)
    else:
        n, nn, sn = k, k, s
    return ratio_estimates(k, s, n, ss, nn, sn)


def _adjusted(frame: pd.DataFrame) -> MeanLooks:
    """Lin's adjusted means at the pair's covariate mean, with the population term."""
    sums = [
        tuple(frame[prefix + c].to_numpy(dtype=float)
              for c in MEAN_COLUMNS + COVARIATE_COLUMNS)
        for prefix in ("", "control_")
    ]
    a = adjusted_means(*sums)
    defined = np.isfinite(a.estimate) & np.isfinite(a.control_estimate)
    return MeanLooks(
        estimate=a.estimate,
        control_estimate=a.control_estimate,
        variance_var=a.variance_var,
        variance_ctrl=a.variance_ctrl,
        observed_diff=np.where(defined, a.estimate - a.control_estimate, 0.0),
        # Var(m_var - m_ctrl) = S²_var/n_var + S²_ctrl/n_ctrl + (b_var - b_ctrl)² P, clipped
        # at 0 against rounding.
        variance=np.maximum(a.variance_var + a.variance_ctrl - 2.0 * a.covariance, 0.0),
        covariance=a.covariance,
    )


def mean_looks(frame: pd.DataFrame, kind: MetricKind) -> MeanLooks:
    """The estimates and variances (Welch, delta-method or Lin's) at every look of a frame."""
    if kind == MetricKind.ADJUSTED_MEAN:
        return _adjusted(frame)
    r_v, v_v, def_v, _ = _arm(frame, "", kind)
    r_c, v_c, def_c, _ = _arm(frame, "control_", kind)
    defined = def_v & def_c
    return MeanLooks(
        estimate=r_v,
        control_estimate=r_c,
        variance_var=v_v,
        variance_ctrl=v_c,
        observed_diff=np.where(defined, r_v - r_c, 0.0),
        variance=v_v + v_c,
        covariance=np.zeros_like(v_v),
    )


def _optional(x: float) -> Optional[float]:
    return float(x) if np.isfinite(x) else None


def _look_fields(frame, columns, looks: MeanLooks) -> List[Dict[str, Any]]:
    rows = look_counts(frame, columns)
    for i, row in enumerate(rows):
        row["units"] = int(row["units"])
        row["control_units"] = int(row["control_units"])
        row.update(
            estimate=_optional(looks.estimate[i]),
            control_estimate=_optional(looks.control_estimate[i]),
            observed_diff=float(looks.observed_diff[i]),
            variance=_optional(looks.variance[i]),
        )
    return rows


def _flags(looks: MeanLooks) -> List[RiskFlag]:
    return [] if looks.informative.any() else [RiskFlag.INSUFFICIENT_VARIANCE]


def msprt_mean_trajectories(
    engine,
    df: pd.DataFrame,
    mde: float,
    alpha: float,
    beta: float,
    num_variants: Optional[int],
    max_units: Optional[int],
    control_group_name: str,
    look_id: Optional[str],
) -> List[SequentialMeanTrajectory]:
    """``SequentialEngine.process_mean_trajectory``; ``engine`` gives the boundaries and status."""
    mde = float(mde)
    if not (math.isfinite(mde) and mde > 0):
        raise ValueError(f"mde must be a positive absolute difference, got {mde}.")
    kind, columns, frames = metric_frames(df, control_group_name)
    m = len(frames) if num_variants is None else int(num_variants)
    if m < len(frames):
        raise ValueError(
            f"num_variants is {m}, but df has {len(frames)} challengers; the Bonferroni "
            "correction needs at least their number."
        )
    tau = mde ** 2
    upper, lower = engine.calculate_boundaries(alpha, beta, m)
    settings = echo(
        trajectory_hash(frames, columns),
        look_id=look_id,
        alpha=float(alpha),
        alpha_per_comparison=float(alpha) / m,
        correction=Correction.BONFERRONI if m > 1 else Correction.NONE,
        alternative=AlternativeHypothesis.TWO_SIDED,
        tau=tau,
        mde=mde,
        metric_kind=kind,
        type_ii_error=float(beta),
        max_visitors=None if max_units is None else int(max_units),
    )
    z_alpha = float(norm.ppf(1.0 - alpha))
    results = []
    for variant, frame in frames:
        looks = mean_looks(frame, kind)
        ok = looks.informative
        llr = mixture_llr(looks.observed_diff, looks.variance, tau)
        se = np.sqrt(np.where(ok, looks.variance, 1.0))
        power = np.where(ok, norm.cdf(mde / se - z_alpha), 0.0)
        p_value = np.minimum.accumulate(np.minimum(1.0, np.exp(-llr)))
        ci = running_intersection(
            *mixture_intervals_plugin(looks.observed_diff, looks.variance, tau, upper)
        )
        units = frame["units"].to_numpy(dtype=float)
        status = engine._assign_status(
            pd.DataFrame(
                {"llr": llr, "observed_diff": looks.observed_diff, "units": units}),
            upper, lower, "units", max_units,
        )
        trajectory_looks = [
            SequentialMeanLook(
                **fields,
                llr=float(llr[i]),
                upper_bound=float(upper),
                lower_bound=float(lower),
                power=float(power[i]),
                est_beta=float(1.0 - power[i]),
                status=status[i],
                always_valid_p_value=float(p_value[i]),
                ci_diff_low=ci[i][0],
                ci_diff_high=ci[i][1],
            )
            for i, fields in enumerate(_look_fields(frame, columns, looks))
        ]
        results.append(SequentialMeanTrajectory(
            variant_name=variant,
            control_name=control_group_name,
            looks=trajectory_looks,
            risk_flags=_flags(looks),
            analysis_settings=settings,
        ))
    return results


def _agreeing(half: float, gap: float, crossed: bool) -> float:
    """The half-width moved by one unit in the last place where rounding would make the
    interval disagree with the status at a tie: excluding 0 exactly when the look crossed."""
    if crossed and half >= gap:
        return float(np.nextafter(gap, 0.0))
    if not crossed and half <= gap:
        return float(np.nextafter(gap, math.inf))
    return half


def _repeated_interval(
    looks: MeanLooks, row: int, bound: float, alternative: AlternativeHypothesis
) -> Dict[str, float]:
    """
    The repeated interval at the look in ``row`` (section 4.3): observed_diff +- c sqrt(V) for
    the difference, Fieller's interval at c for the ratio of the means (with their covariance,
    nonzero for an adjusted mean), minus 1. The open side
    of a one-sided test, an infinite c and a look without variance give (-inf, inf).
    """
    ends = [-math.inf, math.inf, -math.inf, math.inf]
    if row >= 0 and math.isfinite(bound) and looks.informative[row]:
        d = float(looks.observed_diff[row])
        sd = math.sqrt(float(looks.variance[row]))
        z = d / sd
        if alternative == AlternativeHypothesis.TWO_SIDED:
            half = _agreeing(bound * sd, abs(d), abs(z) >= bound)
        elif alternative == AlternativeHypothesis.GREATER:
            half = _agreeing(bound * sd, d, z >= bound)
        else:
            half = _agreeing(bound * sd, -d, -z >= bound)
        ratio = fieller_interval(
            float(looks.estimate[row]), float(looks.control_estimate[row]),
            float(looks.variance_var[row]), float(looks.variance_ctrl[row]),
            float(looks.covariance[row]), bound,
        )
        ends = [d - half, d + half, ratio.low - 1.0, ratio.high - 1.0]
        if alternative == AlternativeHypothesis.GREATER:
            ends[1], ends[3] = math.inf, math.inf
        elif alternative == AlternativeHypothesis.LESS:
            ends[0], ends[2] = -math.inf, -math.inf
    keys = ("ci_diff_low", "ci_diff_high", "ci_relative_low", "ci_relative_high")
    return dict(zip(keys, ends))


def gsd_mean_trajectories(
    engine,
    df: pd.DataFrame,
    alpha: float,
    max_units: int,
    spending_method: GSDSpendingMethod,
    control_group_name: str,
    alternative: AlternativeHypothesis,
    look_id: Optional[str],
) -> List[GroupSequentialMeanTrajectory]:
    """``GSDEngine.process_mean_trajectory``; ``engine`` gives the boundaries and status."""
    if not max_units > 0:
        raise ValueError("max_units must be positive.")
    alternative = AlternativeHypothesis(alternative)
    spending_method = GSDSpendingMethod(spending_method)
    kind, columns, frames = metric_frames(df, control_group_name)
    m = len(frames)
    level = 1.0 - (1.0 - alpha) ** (1.0 / m) if m > 1 else alpha
    settings = echo(
        trajectory_hash(frames, columns),
        look_id=look_id,
        alpha=float(alpha),
        alpha_per_comparison=float(level),
        correction=Correction.SIDAK if m > 1 else Correction.NONE,
        alternative=alternative,
        max_visitors=int(max_units),
        spending_function=spending_method,
        metric_kind=kind,
    )
    results = []
    for variant, frame in frames:
        looks = mean_looks(frame, kind)
        ok = looks.informative
        z = np.where(
            ok, looks.observed_diff / np.sqrt(np.where(ok, looks.variance, 1.0)), 0.0
        )
        cols = engine._evaluate(
            frame["units"].to_numpy(
                dtype=float), frame["control_units"].to_numpy(dtype=float),
            z, level, max_units, spending_method, alternative,
        )
        intervals = {
            row: _repeated_interval(
                looks, row, float(cols["z_bound"][row]
                                  ) if row >= 0 else math.inf, alternative
            )
            for row in set(cols["look"])
        }
        trajectory_looks = [
            GroupSequentialMeanLook(
                **fields,
                information_fraction=float(cols["information_fraction"][i]),
                z_score=float(z[i]),
                alpha_spent=float(cols["alpha_spent"][i]),
                z_bound=float(cols["z_bound"][i]),
                status=cols["status"][i],
                **intervals[cols["look"][i]],
            )
            for i, fields in enumerate(_look_fields(frame, columns, looks))
        ]
        results.append(GroupSequentialMeanTrajectory(
            variant_name=variant,
            control_name=control_group_name,
            looks=trajectory_looks,
            risk_flags=_flags(looks),
            repeated_p_value=float(cols["repeated_p_value"]),
            analysis_settings=settings,
        ))
    return results


__all__: Sequence[str] = [
    "COVARIATE_COLUMNS",
    "MEAN_COLUMNS",
    "RATIO_COLUMNS",
    "MeanLooks",
    "gsd_mean_trajectories",
    "mean_looks",
    "metric_frames",
    "msprt_mean_trajectories",
]
