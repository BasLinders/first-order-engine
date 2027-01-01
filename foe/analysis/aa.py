"""
``aa_check()``: an A/A test, or the period before an experiment, in one call (roadmap item A7;
design note docs/dev/design/aa-checks.md). It reads rows from any source under the caller's column
names.
"""

import math
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from foe.analysis.facade import SRM_ALPHA
from foe.analysis.units import _arms, _units, check_units
from foe.continuous.mean_test import mean_test_from_sums
from foe.core.input_hash import coded, input_hash, numeric
from foe.core.models import (
    AACheck,
    AAMetricRow,
    AAPeriod,
    AAStatus,
    AATest,
    AlternativeHypothesis,
    Correction,
    MeanRoute,
    MeanSums,
    ResampledRate,
    ResampleUnit,
    RiskFlag,
    SrmCheck,
    UnitCheck,
)
from foe.core.models.flags import ordered_flags
from foe.core.models.settings import echo
from foe.core.wording import fmt_p_value
from foe.frequentist.confidence import compute_score_intervals
from foe.frequentist.inference import p_value_from_z
from foe.srm.engine import SRMEngine
from foe.stats.distributions import norm
from foe.stats.goodness_of_fit import detectable_loss
from foe.stats.multiple_testing import holm
from foe.stats.proportions import wilson_interval
from foe.stats.reassignment import binomial_upper_p, reassigned_sums, welch_p_values
from foe.stats.score import two_sample_score_z

LOSS_POWER = 0.8
RESAMPLED_RATE_ALPHA = 0.01
_ROUNDING = 1e-12
_TWO_SIDED = AlternativeHypothesis.TWO_SIDED
_TEST_NAMES = {AATest.SCORE: "score test", AATest.WELCH: "Welch test"}
_MEAN_TESTS = {MeanRoute.NORMAL: AATest.WELCH, MeanRoute.LOGNORMAL: AATest.LOGNORMAL}


class _Metric(NamedTuple):
    """One metric over the units in its test: each unit's arm, and its rows, total and sum of
    squared row values."""

    name: str
    arm: np.ndarray
    rows: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    binary_rows: bool

    @property
    def is_rate(self) -> bool:
        return bool(np.isin(self.total, (0.0, 1.0)).all())


def aa_check(
    rows: pd.DataFrame,
    variant_col: str,
    metrics: Union[str, Sequence[str]],
    unit_col: str,
    variants: Optional[Sequence[str]] = None,
    expected_split: Optional[Sequence[float]] = None,
    period: Union[AAPeriod, str] = AAPeriod.EXPERIMENT,
    alpha: float = 0.05,
    zero_if_missing: Union[str, Sequence[str]] = (),
    resamples: int = 0,
    resample_per: Union[ResampleUnit, str] = ResampleUnit.UNIT,
    seed: Optional[int] = None,
) -> AACheck:
    """
    Checks an A/A test: identical variants, so whatever differs is chance or a fault in the setup.

    The same check reads the period before an experiment, where a difference means that the
    variants were not alike at the start (``period="pre_period"``).

    Args:
        rows: One row per unit (user), or several (one per order), from any source. Include the
            units on which nothing happened.
        variant_col: The variant. Compared as text.
        metrics: Numeric columns. A unit's value is the sum over its rows. A metric whose every
            total is 0 or 1 is a rate; any other is a mean per unit.
        unit_col: The unit's id. Missing values and blank text count as no id.
        variants: The variants, the control first. None: every label in the data, sorted.
        expected_split: Planned weights in the order of ``variants``. None: equal.
        period: "experiment" for a live A/A test, "pre_period" for data from before an experiment.
        alpha: Level of the metrics together, and of each resampled test.
        zero_if_missing: The metrics where a missing value means that nothing happened, such as
            revenue without an order. In the others it means unknown: they are checked for values
            missing more often in one variant, and a unit with a missing value is left out of that
            metric's test.
        resamples: Times to assign the units again at random and test, to estimate how often the
            test on each metric finds a difference by chance. 0: none. 2,000 gives a standard
            error of 0.5 points at 5%.
        resample_per: What the resampled test takes as one observation. "unit" is the right one;
            "row" shows what a test per order or session does when users are assigned. Units are
            reassigned with all their rows either way.
        seed: Seed of the resampling. None draws one, and ``analysis_settings.seed`` has it.

    Returns:
        AACheck: ``status`` is "problem_found" for a sample ratio mismatch (at 0.01), an outcome
        missing more often in one variant (at 0.01) or, in a live A/A test, any unit in several
        variants; "difference_found" when only a metric differs, which chance does in a share
        ``alpha`` of the correct setups; and "no_problem_found".

        Units seen in several variants are counted in ``units`` and left out of the sample ratio
        check and the metrics, as their variant is not clear. With an unequal split, units that
        were assigned twice can cause a mismatch by being left out.

        ``metrics`` has the score test for a rate and ``mean_test_from_sums`` for a mean, with
        Holm's correction over all of them. ``resampling`` uses the score test and Welch's test.

        risk_flags: those of ``check_units``; ``srm_detected``; ``insufficient_variance`` when a
        metric does not vary; ``resampled_rate_above_alpha`` when a resampled rate is above
        ``alpha`` (exact binomial test at 0.01). The last says that the test does not suit the
        metric, not that the setup is wrong, and does not change the status.

    Raises:
        ValueError: As ``check_units``; on no metrics, a metric that is not numeric or not finite,
            fewer than 2 units with a value in a variant, or an option out of range.
    """
    metrics, zero = _names(metrics), _names(zero_if_missing)
    period, resample_per = AAPeriod(period), ResampleUnit(resample_per)
    _validate(metrics, zero, alpha, resamples)
    units = check_units(rows, unit_col, variant_col, [m for m in metrics if m not in zero],
                        variants=variants)
    labels = units.variants
    split = _split(expected_split, len(labels))
    values = {name: _numbers(rows[name], name, name in zero) for name in metrics}
    arm, _ = _arms(rows[variant_col], labels)
    unit = _units(rows[unit_col])
    used, index, unit_arm = _single_arm_units(arm, unit)

    srm = SRMEngine.calculate_chi_squared(
        np.bincount(unit_arm, minlength=len(labels)).tolist(), split, alpha=SRM_ALPHA)
    loss = detectable_loss(unit_arm.size, split, SRM_ALPHA,
                           LOSS_POWER) if unit_arm.size else None
    per_unit = [_per_unit(name, values[name][used], index, unit_arm, labels)
                          for name in metrics]
    level = alpha / (len(metrics) * (len(labels) - 1))
    tested, constant = _compare(per_unit, labels, alpha, level)

    resampling: List[ResampledRate] = []
    if resamples:
        seed = int(np.random.default_rng().integers(2 ** 31)) if seed is None else seed
        shares = np.asarray(split) / sum(split)
        for metric, stream in zip(per_unit, np.random.SeedSequence(seed).spawn(len(per_unit))):
            resampling += _resample(metric, labels, shares, alpha, resamples, resample_per,
                                    np.random.default_rng(stream))

    status = _status(units, srm, tested, period)
    flags = [*units.risk_flags, *srm.risk_flags]
    if constant:
        flags.append(RiskFlag.INSUFFICIENT_VARIANCE)
    if any(r.is_above_alpha for r in resampling):
        flags.append(RiskFlag.RESAMPLED_RATE_ABOVE_ALPHA)
    hashed = [numeric("unit", np.where(unit >= 0, unit, np.nan)),
              coded("arm", arm, range(len(labels)))]
    hashed += [numeric("metric", values[name]) for name in metrics]
    return AACheck(
        period=period,
        status=status,
        variants=labels,
        units=units,
        srm=srm,
        smallest_detectable_loss=loss,
        metrics=tested,
        resampling=resampling,
        conclusion=_conclusion(status, period, units, srm,
                               tested, resampling, loss, alpha),
        risk_flags=ordered_flags(flags),
        analysis_settings=echo(
            input_hash(hashed, sort_rows=True), alpha=alpha, alpha_per_comparison=level,
            correction=Correction.HOLM if level < alpha else Correction.NONE,
            alternative=_TWO_SIDED, expected_ratio=split, unit_col=unit_col,
            n_samples=resamples or None, seed=seed if resamples else None,
        ),
    )


def _names(given: Union[str, Sequence[str]]) -> List[str]:
    return [given] if isinstance(given, str) else list(given)


def _validate(metrics: List[str], zero: List[str], alpha: float, resamples: int) -> None:
    if not metrics or len(set(metrics)) != len(metrics):
        raise ValueError(
            f"metrics must name at least one column, each once; got {metrics}.")
    unknown = [name for name in zero if name not in metrics]
    if unknown:
        raise ValueError(f"zero_if_missing names {unknown}, which are not in metrics.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if resamples < 0:
        raise ValueError(f"resamples must be at least 0, got {resamples}.")


def _split(expected: Optional[Sequence[float]], k: int) -> List[float]:
    split = [1.0] * k if expected is None else [float(w) for w in expected]
    if len(split) != k or not all(w > 0 and math.isfinite(w) for w in split):
        raise ValueError(f"expected_split needs one positive weight for each of the {k} variants; "
                         f"got {split}.")
    return split


def _numbers(column: pd.Series, name: str, zero: bool) -> np.ndarray:
    """The metric per row as floats, missing as NaN or 0."""
    try:
        x = pd.to_numeric(column).to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"The metric {name!r} is not numeric.") from error
    if np.isinf(x).any():
        raise ValueError(f"The metric {name!r} has infinite values.")
    return np.where(np.isnan(x), 0.0 if zero else np.nan, x)


def _single_arm_units(arm: np.ndarray, unit: np.ndarray
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows of units seen in one arm only (a mask over all rows), each such row's unit as an
    index, and each unit's arm."""
    used = (arm >= 0) & (unit >= 0)
    ids, index = np.unique(unit[used], return_inverse=True)
    low, high = np.full(ids.size, np.iinfo(np.int64).max), np.full(ids.size, -1)
    np.minimum.at(low, index, arm[used])
    np.maximum.at(high, index, arm[used])
    single = low == high
    mask = used.copy()
    mask[used] = single[index]
    return mask, (np.cumsum(single) - 1)[index[single[index]]], low[single]


def _per_unit(name: str, x: np.ndarray, index: np.ndarray, unit_arm: np.ndarray,
              labels: List[str]) -> _Metric:
    """The metric per unit, without the units that miss a value."""
    # In an order of their own: the last digits of a sum depend on it, and the lognormal test's
    # draws on every digit.
    order = np.lexsort((x, index))
    x, index = x[order], index[order]
    n = unit_arm.size
    known = np.bincount(index, weights=np.isnan(x), minlength=n) == 0
    in_test = np.bincount(unit_arm[known], minlength=len(labels))
    if in_test.min() < 2:
        raise ValueError(
            f"The metric {name!r} needs at least 2 units with a value in every variant, not "
            f"counting units seen in several variants; got {dict(zip(labels, in_test.tolist()))}. "
            "check_units shows what the rows contain."
        )
    kept = x[known[index]]
    total = np.bincount(index, weights=x, minlength=n)[known]
    size = np.bincount(index, weights=np.abs(x), minlength=n)[known]
    # A refund that cancels an order leaves 0, not the rounding of the sum.
    total = np.where(np.abs(total) <= _ROUNDING * size, 0.0, total)
    return _Metric(
        name=name,
        arm=unit_arm[known],
        rows=np.bincount(index, minlength=n)[known].astype(float),
        total=total,
        squares=np.bincount(index, weights=x * x, minlength=n)[known],
        binary_rows=bool(np.isin(kept, (0.0, 1.0)).all()),
    )


def _compare(per_unit: List[_Metric], labels: List[str], alpha: float, level: float
             ) -> Tuple[List[AAMetricRow], bool]:
    """Every metric's challengers against the control, with Holm's correction over all; whether
    some metric did not vary."""
    found: List[Dict] = []
    constant = False
    for metric in per_unit:
        if metric.is_rate:
            tests = _rates(metric, labels, level)
        else:
            tests = _means(metric, labels, level)
        constant |= bool(np.ptp(metric.total) == 0.0)
        found += tests
    adjusted = holm([row["p_value"] for row in found])
    return [
        AAMetricRow(**row, control_label=labels[0], adjusted_p_value=float(p),
                    is_different=bool(p < alpha))
        for row, p in zip(found, adjusted)
    ], constant


def _rates(metric: _Metric, labels: List[str], level: float) -> List[Dict]:
    n = np.bincount(metric.arm, minlength=len(labels))
    x = np.bincount(metric.arm, weights=metric.total, minlength=len(labels))
    out = []
    for j in range(1, len(labels)):
        z = float(two_sample_score_z(x[j], n[j], x[0], n[0]))
        ci, _ = compute_score_intervals(x[0], n[0], x[j], n[j], level)
        out.append(dict(
            metric=metric.name, variant_label=labels[j], test=AATest.SCORE, units=int(
                n[j]),
            control_units=int(n[0]), estimate=x[j] / n[j], control_estimate=x[0] / n[0],
            absolute_diff=x[j] / n[j] - x[0] / n[0], ci_diff=ci,
            p_value=p_value_from_z(z, _TWO_SIDED),
        ))
    return out


def _means(metric: _Metric, labels: List[str], level: float) -> List[Dict]:
    sums = [MeanSums.from_values(label, metric.total[metric.arm == j])
            for j, label in enumerate(labels)]
    # It divides its alpha over the challengers.
    results = mean_test_from_sums(
        sums, kpi=metric.name, alpha=level * (len(labels) - 1))
    return [
        dict(metric=metric.name, variant_label=r.variant_label, test=_MEAN_TESTS[r.route],
             units=s.units, control_units=sums[0].units, estimate=r.mean,
             control_estimate=r.control_mean, absolute_diff=r.absolute_diff, ci_diff=r.ci_diff,
             p_value=r.p_value)
        for r, s in zip(results, sums[1:])
    ]


def _resample(metric: _Metric, labels: List[str], shares: np.ndarray, alpha: float,
              resamples: int, per: ResampleUnit, rng: np.random.Generator) -> List[ResampledRate]:
    by_row = per == ResampleUnit.ROW
    rate = metric.binary_rows if by_row else metric.is_rate
    if by_row:
        columns = [metric.rows, metric.total, metric.squares]
    else:
        columns = [np.ones(metric.total.size), metric.total, metric.total ** 2]
    rejected = np.zeros(len(labels) - 1, dtype=int)
    for sums in reassigned_sums(np.column_stack(columns), shares, resamples, rng):
        n, s, q = sums[:, :, 0], sums[:, :, 1], sums[:, :, 2]
        for j in range(1, len(labels)):
            if rate:
                p = _score_p_values(s[:, j], n[:, j], s[:, 0], n[:, 0])
            else:
                p = welch_p_values(n[:, j], s[:, j], q[:, j], n[:, 0], s[:, 0], q[:, 0])
            rejected[j - 1] += int((p < alpha).sum())
    out = []
    for label, count in zip(labels[1:], rejected.tolist()):
        p = binomial_upper_p(count, resamples, alpha)
        out.append(ResampledRate(
            metric=metric.name, variant_label=label, control_label=labels[0],
            test=AATest.SCORE if rate else AATest.WELCH, resample_per=per, resamples=resamples,
            rejections=count, rate=count / resamples, ci_rate=wilson_interval(count, resamples),
            p_value=p, is_above_alpha=p < RESAMPLED_RATE_ALPHA,
        ))
    return out


def _score_p_values(x1, n1, x0, n0) -> np.ndarray:
    """Two-sided p-values of the score test; 1 where an arm is empty."""
    ok = (n1 > 0) & (n0 > 0)
    p = np.ones(ok.shape)
    p[ok] = 2.0 * norm.sf(np.abs(two_sample_score_z(x1[ok], n1[ok], x0[ok], n0[ok])))
    return p


def _status(units: UnitCheck, srm: SrmCheck, tested: List[AAMetricRow], period: AAPeriod
            ) -> AAStatus:
    if (srm.is_mismatch or any(o.is_imbalanced for o in units.blank_outcomes)
            or (period == AAPeriod.EXPERIMENT and units.cross_arm_units)):
        return AAStatus.PROBLEM_FOUND
    if any(row.is_different for row in tested):
        return AAStatus.DIFFERENCE_FOUND
    return AAStatus.NO_PROBLEM_FOUND


def _conclusion(status: AAStatus, period: AAPeriod, units: UnitCheck, srm: SrmCheck,
                tested: List[AAMetricRow], resampling: List[ResampledRate],
                loss: Optional[float], alpha: float) -> str:
    live = period == AAPeriod.EXPERIMENT
    parts = []
    if status == AAStatus.PROBLEM_FOUND:
        found = []
        if srm.is_mismatch:
            found.append("the variants' sizes do not match the planned split "
                         f"({fmt_p_value(srm.p_value)})")
        found += [f"{o.outcome!r} is missing more often in some variants than in others "
                  f"({fmt_p_value(o.p_value)})" for o in units.blank_outcomes if o.is_imbalanced]
        if live and units.cross_arm_units:
            found.append(f"{units.cross_arm_units:,} of {units.units:,} units "
                         f"({units.cross_arm_share:.2%}) were seen in more than one variant")
        parts.append(f"Problem found: {'; '.join(found)}.")
        parts.append("Find the cause and repeat the A/A test before relying on this setup."
                     if live else
                     "Find the cause before reading the experiment that these units are in.")
    different = [f"{r.metric!r} for {r.variant_label!r} (adjusted {fmt_p_value(r.adjusted_p_value)})"
                 for r in tested if r.is_different]
    if different:
        what = "between variants that should be identical" if live else "before the experiment"
        parts.append(f"A difference {what}: {', '.join(different)}.")
        if status == AAStatus.DIFFERENCE_FOUND:
            parts.append(f"Chance alone does this in {alpha * 100:.3g}% of correct setups. " + (
                "Repeat the A/A test before changing the setup." if live else
                "An analysis adjusted for the pre-period values allows for it."))
    if status == AAStatus.NO_PROBLEM_FOUND:
        parts.append(
            "No problem found in the assignment, the variants' sizes or the metrics.")
        parts.append(
            "The sample is too small to find even the loss of a whole variant reliably."
            if loss is None else
            f"A loss of one variant's units is found with {LOSS_POWER:.0%} power only from "
            f"{loss:.2%}.")
    if not live and units.cross_arm_units:
        parts.append(f"{units.cross_arm_units:,} of {units.units:,} units "
                     f"({units.cross_arm_share:.2%}) were seen in more than one variant and were "
                     "left out.")
    for r in resampling:
        if r.is_above_alpha:
            parts.append(
                f"With the units assigned at random, the {_TEST_NAMES[r.test]} per "
                f"{r.resample_per.value} finds a difference in {r.metric!r} for "
                f"{r.variant_label!r} in {r.rate:.1%} of cases instead of {alpha * 100:.3g}%, so "
                "its p-values are too small on these data.")
    return " ".join(parts)


__all__ = ["LOSS_POWER", "RESAMPLED_RATE_ALPHA", "aa_check"]
