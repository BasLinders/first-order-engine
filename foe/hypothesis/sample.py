"""
Hypothesis tests on one sample and on paired samples (roadmap item C8.1).

Derivation, evidence and decisions: docs/dev/derivations/sample-tests.md. Reader's guide:
docs/sample-tests.md.

- ``test_rate``: one rate against p0 (corrected score by default; exact and mid-p on request).
- ``test_mean``: one mean against mu0 (the lognormal test when the log values pass the check,
  the t-test otherwise).
- ``test_paired_rates``: the difference of two measurements' rates on the same units against
  lambda0 (Tango's score test; exact conditional and mid-p at lambda0 = 0).
- ``test_paired_means``: the mean difference of two measurements against delta0 (t-test on the
  differences).

Each returns a ``SampleTestResult``. These are tests on existing data, outside an experiment:
no SRM check, no recommendation, no correction for many tests.
"""

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from foe.continuous.lognormal import DRAWS, SEED, _draws, group_streams
from foe.continuous.paths import looks_lognormal
from foe.core.input_hash import input_hash, numeric
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    RiskFlag,
    SampleEstimand,
    SampleTestMethod,
    SampleTestResult,
)
from foe.core.models.settings import echo
from foe.core.wording import fmt_p_value
from foe.stats import distributions as dist
from foe.stats import sample_tests as st

SPARSE_EVENTS = 5

_METHOD_NAMES = {
    SampleTestMethod.SCORE: "corrected score test",
    SampleTestMethod.EXACT: "exact test",
    SampleTestMethod.MID_P: "mid-p test",
    SampleTestMethod.T: "t-test",
    SampleTestMethod.LOGNORMAL: "lognormal test",
    SampleTestMethod.TANGO: "score test of Tango",
}

_ESTIMAND_NAMES = {
    SampleEstimand.RATE: "The rate",
    SampleEstimand.MEAN: "The mean",
    SampleEstimand.PAIRED_RATE_DIFFERENCE: "The difference in rate (first minus second)",
    SampleEstimand.PAIRED_MEAN_DIFFERENCE: "The mean difference (first minus second)",
}


# --------------------------------------------------------------------------------------- #
# Shared pieces
# --------------------------------------------------------------------------------------- #


def _alternative(alternative) -> AlternativeHypothesis:
    try:
        return AlternativeHypothesis(alternative)
    except ValueError:
        raise ValueError(
            f"alternative must be 'two-sided', 'greater' or 'less', not {alternative!r}."
        ) from None


def _alpha(alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha}.")
    return float(alpha)


def _method(method, allowed: Sequence[SampleTestMethod]) -> SampleTestMethod:
    try:
        m = SampleTestMethod(method)
    except ValueError:
        m = None
    if m not in allowed:
        names = ", ".join(repr(a.value) for a in allowed)
        raise ValueError(f"method must be one of {names}, not {method!r}.")
    return m


def _p_from_tails(upper: float, lower: float, alt: AlternativeHypothesis) -> float:
    """upper: P(as large or larger than observed), lower: P(as small or smaller)."""
    if alt == AlternativeHypothesis.GREATER:
        p = upper
    elif alt == AlternativeHypothesis.LESS:
        p = lower
    else:
        p = st.two_sided(upper, lower)
    return float(min(max(p, 0.0), 1.0))


def _z_tails(z: float) -> tuple:
    return float(dist.norm.sf(z)), float(dist.norm.cdf(z))


def _interval(lower_at, upper_at, alpha: float, alt: AlternativeHypothesis,
              low_end: float, high_end: float) -> tuple:
    """lower_at(level) and upper_at(level) give a limit whose tail is ``level``."""
    if alt == AlternativeHypothesis.TWO_SIDED:
        return float(lower_at(alpha / 2.0)), float(upper_at(alpha / 2.0))
    if alt == AlternativeHypothesis.GREATER:
        return float(lower_at(alpha)), high_end
    return low_end, float(upper_at(alpha))


def _array(name: str, values) -> np.ndarray:
    x = np.asarray(values, dtype=float).reshape(-1)
    if x.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} has missing or non-finite values; remove them first.")
    return x


def _binary(name: str, values) -> np.ndarray:
    x = _array(name, values)
    if not np.all((x == 0) | (x == 1)):
        raise ValueError(f"{name} must hold 0 and 1 (or False and True) only.")
    return x


def _count(name: str, value) -> int:
    if value is None or isinstance(value, bool) or float(value) != math.floor(float(value)):
        raise ValueError(f"{name} must be a whole number, not {value!r}.")
    if value < 0:
        raise ValueError(f"{name} must not be negative, not {value!r}.")
    return int(value)


def _fmt(v: float) -> str:
    if v is None:
        return "undefined"
    if math.isinf(v):
        return "infinity" if v > 0 else "minus infinity"
    return f"{v:.4g}"


def _conclusion(estimand: SampleEstimand, method: SampleTestMethod, estimate: float,
                null_value: float, ci, p_value: Optional[float], alpha: float,
                alt: AlternativeHypothesis, detail: str = "") -> str:
    name = _ESTIMAND_NAMES[estimand]
    head = f"{name} is {_fmt(estimate)}{detail}, against {_fmt(null_value)} under the null."
    if p_value is None:
        return head + " No test: the values do not vary (the standard deviation is 0)."
    level = f"{1 - alpha:.0%}"
    if alt == AlternativeHypothesis.TWO_SIDED:
        band = f"{level} interval {_fmt(ci[0])} to {_fmt(ci[1])}"
        claim = f"differs from {_fmt(null_value)}"
    elif alt == AlternativeHypothesis.GREATER:
        band = f"{level} lower bound {_fmt(ci[0])}"
        claim = f"is above {_fmt(null_value)}"
    else:
        band = f"{level} upper bound {_fmt(ci[1])}"
        claim = f"is below {_fmt(null_value)}"
    body = f" By the {_METHOD_NAMES[method]}, {fmt_p_value(p_value)}; {band}."
    if p_value < alpha:
        verdict = f" Significant at alpha = {alpha:g}: the data show that it {claim}."
    else:
        verdict = (f" Not significant at alpha = {alpha:g}: the data do not show that it "
                   f"{claim}.")
    return head + body + verdict


def _result(*, estimand, method, alt, alpha, null_value, n, estimate, ci, p_value, statistic,
            flags, diagnostics, settings, detail="") -> SampleTestResult:
    return SampleTestResult(
        estimand=estimand, method=method, alternative=alt, alpha=alpha,
        null_value=float(null_value), n=int(n), estimate=float(estimate), ci=ci,
        p_value=p_value, statistic=statistic,
        is_significant=bool(p_value is not None and p_value < alpha),
        risk_flags=flags, diagnostics=diagnostics,
        conclusion=_conclusion(estimand, method, estimate, null_value, ci, p_value, alpha, alt,
                               detail),
        analysis_settings=settings,
    )


# --------------------------------------------------------------------------------------- #
# One rate
# --------------------------------------------------------------------------------------- #


def test_rate(
    events: Optional[int] = None,
    n: Optional[int] = None,
    *,
    null_value: float,
    values: Optional[Sequence[Any]] = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    method: str = "score",
    look_id: Optional[str] = None,
) -> SampleTestResult:
    """
    Test one rate against a stated value: H0: p = null_value.

    Args:
        events: the number of units with the event. Pass it with ``n``, or pass ``values``.
        n: the number of units.
        values: 0 / 1 per unit, instead of ``events`` and ``n``.
        null_value: p0, strictly between 0 and 1, stated in advance.
        alternative: 'two-sided', 'greater' (p > p0) or 'less' (p < p0).
        alpha: level of the test and of the interval (1 - alpha).
        method: 'score' (Laud's corrected score test and the interval that inverts it),
            'exact' (Clopper-Pearson) or 'mid-p'.
        look_id: your identifier for this look, echoed in analysis_settings.

    Returns:
        SampleTestResult with estimand 'rate'. sparse_conversions when there are fewer than 5
        events or 5 non-events: the score test's tails then miss by up to 0.03 (exact holds).
    """
    alt, alpha = _alternative(alternative), _alpha(alpha)
    m = _method(method, (SampleTestMethod.SCORE,
                SampleTestMethod.EXACT, SampleTestMethod.MID_P))
    if values is not None:
        if events is not None or n is not None:
            raise ValueError("Pass either events and n, or values, not both.")
        x01 = _binary("values", values)
        x, n_ = int(x01.sum()), int(x01.size)
        hashed = input_hash([numeric("value", x01)], sort_rows=True)
    else:
        if events is None or n is None:
            raise ValueError("Pass events and n, or values.")
        x, n_ = _count("events", events), _count("n", n)
        hashed = input_hash(
            [numeric("events", [x]), numeric("n", [n_])], sort_rows=False)
    if n_ < 1:
        raise ValueError("n must be at least 1.")
    if x > n_:
        raise ValueError(f"events ({x}) cannot exceed n ({n_}).")
    p0 = float(null_value)
    if not 0.0 < p0 < 1.0:
        raise ValueError(
            f"null_value must be strictly between 0 and 1, not {null_value}.")

    statistic = None
    if m == SampleTestMethod.SCORE:
        statistic = st.rate_score_z(x, n_, p0)
        upper, lower = _z_tails(statistic)

        def lower_at(level):
            return st.rate_score_limit(x, n_, float(dist.norm.isf(level)), "lower")

        def upper_at(level):
            return st.rate_score_limit(x, n_, float(dist.norm.isf(level)), "upper")
    elif m == SampleTestMethod.EXACT:
        upper, lower = st.rate_exact_tails(x, n_, p0)

        def lower_at(level):
            return st.rate_exact_limit(x, n_, level, "lower")

        def upper_at(level):
            return st.rate_exact_limit(x, n_, level, "upper")
    else:
        upper, lower = st.rate_midp_tails(x, n_, p0)

        def lower_at(level):
            return st.rate_midp_limit(x, n_, level, "lower")

        def upper_at(level):
            return st.rate_midp_limit(x, n_, level, "upper")

    p_value = _p_from_tails(upper, lower, alt)
    ci = _interval(lower_at, upper_at, alpha, alt, 0.0, 1.0)
    flags = [RiskFlag.SPARSE_CONVERSIONS] if min(x, n_ - x) < SPARSE_EVENTS else []
    return _result(
        estimand=SampleEstimand.RATE, method=m, alt=alt, alpha=alpha, null_value=p0, n=n_,
        estimate=x / n_, ci=ci, p_value=p_value, statistic=statistic, flags=flags,
        diagnostics={"events": x}, settings=echo(hashed, look_id, alpha=alpha, alternative=alt),
        detail=f" ({x} of {n_})",
    )


# --------------------------------------------------------------------------------------- #
# Means
# --------------------------------------------------------------------------------------- #


def _t_parts(n: int, mean: float, sd: float, mu0: float, alpha: float,
             alt: AlternativeHypothesis):
    """(p_value, ci, statistic) of the t-test, or Nones when sd = 0."""
    if not sd > 0:
        return None, None, None
    se = sd / math.sqrt(n)
    df = n - 1
    t_stat = (mean - mu0) / se
    upper, lower = float(dist.t.sf(t_stat, df)), float(dist.t.cdf(t_stat, df))
    p_value = _p_from_tails(upper, lower, alt)

    def lower_at(level):
        return mean - float(dist.t.isf(level, df)) * se

    def upper_at(level):
        return mean + float(dist.t.isf(level, df)) * se

    ci = _interval(lower_at, upper_at, alpha, alt, -math.inf, math.inf)
    return p_value, ci, float(t_stat)


def _summaries(n, mean, sd) -> tuple:
    if n is None or mean is None or sd is None:
        raise ValueError("Pass the values, or all of n, mean and sd.")
    n_ = _count("n", n)
    mean_, sd_ = float(mean), float(sd)
    if not (math.isfinite(mean_) and math.isfinite(sd_)) or sd_ < 0:
        raise ValueError("mean must be finite and sd finite and not negative.")
    return n_, mean_, sd_


def _t_result(estimand, n_, mean_, sd_, mu0, alpha, alt, hashed, look_id, diagnostics):
    if n_ < 2:
        raise ValueError("The t-test needs at least 2 values.")
    p_value, ci, statistic = _t_parts(n_, mean_, sd_, mu0, alpha, alt)
    flags = [RiskFlag.INSUFFICIENT_VARIANCE] if p_value is None else []
    return _result(
        estimand=estimand, method=SampleTestMethod.T, alt=alt, alpha=alpha, null_value=mu0,
        n=n_, estimate=mean_, ci=ci, p_value=p_value, statistic=statistic, flags=flags,
        diagnostics=diagnostics, settings=echo(
            hashed, look_id, alpha=alpha, alternative=alt),
    )


def test_mean(
    values: Optional[Sequence[float]] = None,
    *,
    null_value: float,
    n: Optional[int] = None,
    mean: Optional[float] = None,
    sd: Optional[float] = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    method: str = "auto",
    look_id: Optional[str] = None,
) -> SampleTestResult:
    """
    Test one mean against a stated value: H0: mean = null_value.

    Args:
        values: the values, one per unit. Or pass n, mean and sd (the sample standard
            deviation, n - 1 in the denominator) for the t-test.
        null_value: mu0, stated in advance.
        alternative: 'two-sided', 'greater' (mean > mu0) or 'less' (mean < mu0).
        alpha: level of the test and of the interval (1 - alpha).
        method: 'auto' (default): the lognormal test when the values are not negative, at
            least 8 are positive, mu0 > 0, and D'Agostino's test on the log of the positive
            values does not reject at 5%; the t-test otherwise. Zeros are units without a
            value (per visitor): the mean is then the share above zero times their mean.
            't': the t-test whatever the data.
        look_id: your identifier for this look, echoed in analysis_settings.

    Returns:
        SampleTestResult with estimand 'mean'. On right-skewed data that is not lognormal no
        test of a mean holds its level (docs/sample-tests.md); insufficient_variance when all
        values are equal (no test).
    """
    alt, alpha = _alternative(alternative), _alpha(alpha)
    if method not in ("auto", "t"):
        raise ValueError(f"method must be 'auto' or 't', not {method!r}.")
    forced_t = method == "t"
    mu0 = float(null_value)
    if not math.isfinite(mu0):
        raise ValueError("null_value must be finite.")

    if values is None:
        n_, mean_, sd_ = _summaries(n, mean, sd)
        hashed = input_hash([numeric("n", [n_]), numeric("mean", [mean_]), numeric("sd", [sd_])],
                            sort_rows=False)
        return _t_result(SampleEstimand.MEAN, n_, mean_, sd_, mu0, alpha, alt, hashed, look_id,
                         {"route": "t", "reason": "summaries"})
    if n is not None or mean is not None or sd is not None:
        raise ValueError("Pass either the values or n, mean and sd, not both.")

    x = _array("values", values)
    hashed = input_hash([numeric("value", x)], sort_rows=True)
    if x.size < 2:
        raise ValueError("The test of a mean needs at least 2 values.")
    nonnegative = bool(np.all(x >= 0))
    positive = int(np.count_nonzero(x > 0))
    passed = bool(not forced_t and nonnegative and mu0 > 0 and looks_lognormal([x]))
    if not passed:
        reason = ("caller" if forced_t else "negative values" if not nonnegative
                  else "null value not positive" if mu0 <= 0 else "check")
        diagnostics = {"route": "t", "reason": reason, "positive_values": positive}
        return _t_result(SampleEstimand.MEAN, int(x.size), float(x.mean()),
                         float(x.std(ddof=1)), mu0, alpha, alt, hashed, look_id, diagnostics)

    unit = AnalysisUnit.PER_VISITOR if positive < x.size else AnalysisUnit.PER_TRANSACTION
    log_mean, _, draws = _draws(group_streams([x])[0], x, unit)
    log_mu0 = math.log(mu0)
    upper, lower = float(np.mean(draws <= log_mu0)), float(np.mean(draws >= log_mu0))
    p_value = _p_from_tails(upper, lower, alt)

    def lower_at(level):
        return math.exp(float(np.quantile(draws, level)))

    def upper_at(level):
        return math.exp(float(np.quantile(draws, 1.0 - level)))

    ci = _interval(lower_at, upper_at, alpha, alt, 0.0, math.inf)
    diagnostics: Dict[str, Any] = {
        "route": "lognormal", "reason": "check", "positive_values": positive,
        "unit": unit.value, "draws": DRAWS, "seed": SEED,
    }
    return _result(
        estimand=SampleEstimand.MEAN, method=SampleTestMethod.LOGNORMAL, alt=alt, alpha=alpha,
        null_value=mu0, n=int(x.size), estimate=math.exp(log_mean), ci=ci, p_value=p_value,
        statistic=float(log_mean - log_mu0), flags=[], diagnostics=diagnostics,
        settings=echo(hashed, look_id, alpha=alpha, alternative=alt, n_samples=DRAWS,
                      seed=SEED, unit=unit),
    )


def test_paired_means(
    first: Optional[Sequence[float]] = None,
    second: Optional[Sequence[float]] = None,
    *,
    differences: Optional[Sequence[float]] = None,
    n: Optional[int] = None,
    mean: Optional[float] = None,
    sd: Optional[float] = None,
    null_value: float = 0.0,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    look_id: Optional[str] = None,
) -> SampleTestResult:
    """
    Test the mean difference of two measurements on the same units: H0: E(first - second) =
    null_value, by the t-test on the differences.

    Args:
        first: the first measurement, one value per unit. Pass it with ``second``, or pass
            ``differences``, or ``n``, ``mean`` and ``sd``.
        second: the second measurement, in the same unit order as ``first``.
        differences: first minus second, one per unit.
        n: the number of pairs, with ``mean`` and ``sd``, for the t-test from summaries.
        mean: the mean of the differences.
        sd: the sample standard deviation of the differences (n - 1 in the denominator).
        null_value: delta0 (default 0).
        alternative: 'two-sided', 'greater' (first above second by more than delta0) or 'less'.
        alpha: level of the test and of the interval (1 - alpha).
        look_id: your identifier for this look, echoed in analysis_settings.

    Returns:
        SampleTestResult with estimand 'paired_mean_difference'. When the two measurements
        differ in shape the differences are skewed and the t-test errs (docs/sample-tests.md).
    """
    alt, alpha = _alternative(alternative), _alpha(alpha)
    d0 = float(null_value)
    if not math.isfinite(d0):
        raise ValueError("null_value must be finite.")
    raw = first is not None or second is not None
    summaries = any(v is not None for v in (n, mean, sd))
    if raw + (differences is not None) + summaries != 1:
        raise ValueError("Pass first and second, or differences, or n, mean and sd.")
    if summaries:
        n_, mean_, sd_ = _summaries(n, mean, sd)
        hashed = input_hash([numeric("n", [n_]), numeric("mean", [mean_]), numeric("sd", [sd_])],
                            sort_rows=False)
    else:
        if differences is not None:
            d = _array("differences", differences)
            hashed = input_hash([numeric("difference", d)], sort_rows=True)
        else:
            if first is None or second is None:
                raise ValueError("Pass both first and second.")
            a, b = _array("first", first), _array("second", second)
            if a.size != b.size:
                raise ValueError(
                    f"first and second differ in length ({a.size}, {b.size}).")
            d = a - b
            hashed = input_hash(
                [numeric("first", a), numeric("second", b)], sort_rows=True)
        n_, mean_ = int(d.size), float(d.mean())
        sd_ = float(d.std(ddof=1)) if d.size > 1 else 0.0
    return _t_result(SampleEstimand.PAIRED_MEAN_DIFFERENCE, n_, mean_, sd_, d0, alpha, alt,
                     hashed, look_id, {})


# --------------------------------------------------------------------------------------- #
# Paired rates
# --------------------------------------------------------------------------------------- #


def test_paired_rates(
    b: Optional[int] = None,
    c: Optional[int] = None,
    n: Optional[int] = None,
    *,
    table: Optional[Sequence[Sequence[int]]] = None,
    first: Optional[Sequence[Any]] = None,
    second: Optional[Sequence[Any]] = None,
    null_value: float = 0.0,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    method: str = "tango",
    look_id: Optional[str] = None,
) -> SampleTestResult:
    """
    Test the difference between two measurements' rates on the same units:
    H0: P(first) - P(second) = null_value.

    Args:
        b: the number of pairs with the event on the first measurement only. Pass it with
            ``c`` and ``n``, or pass ``table``, or ``first`` and ``second``.
        c: the number of pairs with the event on the second measurement only.
        n: the number of pairs.
        table: the 2 x 2 counts [[both, first only], [second only, neither]].
        first: 0 / 1 per unit for the first measurement, with ``second``.
        second: 0 / 1 per unit for the second measurement, in the same unit order.
        null_value: lambda0, strictly between -1 and 1 (default 0).
        alternative: 'two-sided', 'greater' (the first rate above the second by more than
            lambda0) or 'less'.
        alpha: level of the test and of the interval (1 - alpha).
        method: 'tango' (Tango's score test and interval; McNemar's test at lambda0 = 0),
            'exact' (exact conditional) or 'mid-p', the last two for lambda0 = 0 only. The
            interval is Tango's for every method.
        look_id: your identifier for this look, echoed in analysis_settings.

    Returns:
        SampleTestResult with estimand 'paired_rate_difference'; sparse_conversions with fewer
        than 5 discordant pairs (b + c).
    """
    alt, alpha = _alternative(alternative), _alpha(alpha)
    m = _method(method, (SampleTestMethod.TANGO,
                SampleTestMethod.EXACT, SampleTestMethod.MID_P))
    given = [b is not None or c is not None or n is not None, table is not None,
             first is not None or second is not None]
    if sum(given) != 1:
        raise ValueError("Pass b, c and n, or table, or first and second.")
    if table is not None:
        cells = np.asarray(table, dtype=float)
        if cells.shape != (2, 2):
            raise ValueError(
                "table must be 2 x 2: [[both, first only], [second only, neither]].")
        counts = [_count("table cell", v) for v in cells.reshape(-1)]
        b_, c_, n_ = counts[1], counts[2], sum(counts)
        hashed = input_hash([numeric("b", [b_]), numeric("c", [c_]), numeric("n", [n_])],
                            sort_rows=False)
    elif first is not None or second is not None:
        if first is None or second is None:
            raise ValueError("Pass both first and second.")
        f, s = _binary("first", first), _binary("second", second)
        if f.size != s.size:
            raise ValueError(f"first and second differ in length ({f.size}, {s.size}).")
        b_, c_, n_ = int(np.sum((f == 1) & (s == 0))), int(
            np.sum((f == 0) & (s == 1))), int(f.size)
        hashed = input_hash([numeric("first", f), numeric("second", s)], sort_rows=True)
    else:
        if b is None or c is None or n is None:
            raise ValueError("Pass all of b, c and n.")
        b_, c_, n_ = _count("b", b), _count("c", c), _count("n", n)
        hashed = input_hash([numeric("b", [b_]), numeric("c", [c_]), numeric("n", [n_])],
                            sort_rows=False)
    if n_ < 1:
        raise ValueError("n must be at least 1.")
    if b_ + c_ > n_:
        raise ValueError(f"b + c ({b_ + c_}) cannot exceed n ({n_}).")
    lam0 = float(null_value)
    if not -1.0 < lam0 < 1.0:
        raise ValueError(
            f"null_value must be strictly between -1 and 1, not {null_value}.")
    if m != SampleTestMethod.TANGO and lam0 != 0.0:
        raise ValueError(
            f"method={m.value!r} tests null_value = 0 only; use method='tango'.")

    statistic = None
    if m == SampleTestMethod.TANGO:
        statistic = st.tango_z(b_, c_, n_, lam0)
        upper, lower = _z_tails(statistic)
    elif m == SampleTestMethod.EXACT:
        upper, lower = st.paired_exact_tails(b_, c_)
    else:
        upper, lower = st.paired_midp_tails(b_, c_)
    p_value = _p_from_tails(upper, lower, alt)

    def lower_at(level):
        return st.tango_limit(b_, c_, n_, float(dist.norm.isf(level)), "lower")

    def upper_at(level):
        return st.tango_limit(b_, c_, n_, float(dist.norm.isf(level)), "upper")

    ci = _interval(lower_at, upper_at, alpha, alt, -1.0, 1.0)
    flags = [RiskFlag.SPARSE_CONVERSIONS] if b_ + c_ < SPARSE_EVENTS else []
    return _result(
        estimand=SampleEstimand.PAIRED_RATE_DIFFERENCE, method=m, alt=alt, alpha=alpha,
        null_value=lam0, n=n_, estimate=(b_ - c_) / n_, ci=ci, p_value=p_value,
        statistic=statistic, flags=flags,
        diagnostics={"b": b_, "c": c_, "interval_method": SampleTestMethod.TANGO.value},
        settings=echo(hashed, look_id, alpha=alpha, alternative=alt),
        detail=f" (of {n_} pairs, {b_} with the event on the first measurement only and {c_} on "
               "the second only)",
    )


# Not pytest tests: a test module that imports them would otherwise collect them.
for _f in (test_rate, test_mean, test_paired_rates, test_paired_means):
    _f.__test__ = False

__all__ = ["test_mean", "test_paired_means", "test_paired_rates", "test_rate"]
