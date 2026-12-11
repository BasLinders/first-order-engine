"""
Two-part breakdown of a zero-inflated per-visitor KPI.

Per-visitor revenue is mostly zeros (visitors who did not buy) plus a skewed
spend among buyers. No single continuous distribution fits that shape, and a
rank test on it mostly compares how many zeros each variant has. The mean
per visitor factors exactly into the two parts:

    mean per visitor = conversion rate x mean spend per buyer,

so when the zero share is at or above ``zero_inflation_threshold`` the engine
reports, next to its test of means per visitor (the primary result), a test
on each factor:

    conversion       Pearson's chi-squared test of equal conversion rates
                     (G x 2 table, G - 1 df; for 2 variants it equals the
                     pooled two-proportion z-test squared). Same as R's
                     ``chisq.test(table, correct = FALSE)``.
    spend per buyer  the route's own test of means on the positive values
                     only: Welch's ANOVA on the heuristic route, the Gamma
                     GLM Wald test of means on the Gamma route.

Neither part names a winner by itself: a variant can convert more and spend
less per buyer. The breakdown explains *where* a difference per visitor
comes from.
"""

from dataclasses import dataclass

import numpy as np

from foe.core.models import AnalysisUnit, TwoPartResult
from foe.stats import distributions as dist
from foe.continuous.gamma_means import gamma_means_test
from foe.continuous.posthoc import welch_anova

CONVERSION_TEST_NAME = "Pearson's chi-squared test (conversion)"
SPEND_TEST_NAMES = {
    "welch": "Welch's ANOVA (spend per buyer)",
    "gamma": "Gamma GLM Wald test of means (spend per buyer)",
}


@dataclass(frozen=True)
class ConversionTest:
    statistic: float  # Pearson chi^2
    df: int
    p_value: float


def zero_share(groups) -> float:
    """Share of zero values over all groups (NaN ignored); 0.0 when empty."""
    arrs = [np.asarray(g, dtype=float) for g in groups]
    arrs = [a[~np.isnan(a)] for a in arrs]
    n = sum(a.size for a in arrs)
    if n == 0:
        return 0.0
    return float(sum(int((a == 0).sum()) for a in arrs) / n)


def conversion_test(converted, totals) -> ConversionTest:
    r"""
    Pearson chi-squared test that every group has the same conversion rate.

    ``converted[g]`` of ``totals[g]`` rows are positive. With the pooled rate
    \(p = \sum \text{converted} / \sum \text{totals}\), the statistic is

    \[
    X^2 = \sum_g \frac{(x_g - n_g p)^2}{n_g p (1 - p)},
    \]

    referred to \(\chi^2\) with \(G - 1\) df. When no row (or every row)
    converted the rates are trivially equal: \(X^2 = 0\), \(p = 1\).
    """
    x = np.asarray(converted, dtype=float)
    n = np.asarray(totals, dtype=float)
    if x.size < 2:
        raise ValueError("The conversion test needs at least two groups.")
    if np.any(n <= 0) or np.any(x < 0) or np.any(x > n):
        raise ValueError("Each group needs 0 <= converted <= total and total > 0.")
    df = int(x.size - 1)
    p = float(x.sum() / n.sum())
    if p <= 0.0 or p >= 1.0:
        return ConversionTest(statistic=0.0, df=df, p_value=1.0)
    stat = float((((x - n * p) ** 2) / (n * p * (1.0 - p))).sum())
    return ConversionTest(statistic=stat, df=df, p_value=float(dist.chi2.sf(stat, df=df)))


def two_part_breakdown(
    labels, groups, alpha: float, spend_test: str = "welch",
) -> tuple[TwoPartResult, list[str]]:
    """
    Conversion test plus spend-per-buyer test of means (see module
    docstring). ``spend_test`` is "welch" or "gamma". Returns the result and
    any warnings; a spend test that cannot be computed (a variant with fewer
    than two buyers, or constant spend) leaves its fields None with a warning.
    """
    if spend_test not in SPEND_TEST_NAMES:
        raise ValueError(f"spend_test must be one of {sorted(SPEND_TEST_NAMES)}.")
    labels = [str(lbl) for lbl in labels]
    arrs = [np.asarray(g, dtype=float) for g in groups]
    arrs = [a[~np.isnan(a)] for a in arrs]
    positives = [a[a > 0] for a in arrs]
    warnings: list[str] = []

    conv = conversion_test([p.size for p in positives], [a.size for a in arrs])

    spend_name = SPEND_TEST_NAMES[spend_test]
    spend_stat = spend_p = None
    try:
        if spend_test == "welch":
            spend_stat, _, _, spend_p = welch_anova(positives)
        else:
            res = gamma_means_test(labels, positives, AnalysisUnit.PER_TRANSACTION)
            spend_stat, spend_p = res.statistic, res.p_value
    except ValueError as exc:
        warnings.append(
            f"The spend-per-buyer test of the two-part breakdown could not be "
            f"computed ({exc})."
        )

    spend_stat = None if spend_stat is None or not np.isfinite(
        spend_stat) else float(spend_stat)
    spend_p = None if spend_p is None or not np.isfinite(
        spend_p) else float(min(max(spend_p, 0.0), 1.0))

    result = TwoPartResult(
        zero_share=zero_share(arrs),
        conversion_test_name=CONVERSION_TEST_NAME,
        conversion_statistic=conv.statistic,
        conversion_p_value=conv.p_value,
        conversion_is_significant=bool(conv.p_value < alpha),
        conversion_rates={
            lbl: float(p.size / a.size) for lbl, p, a in zip(labels, positives, arrs)
        },
        spend_test_name=spend_name,
        spend_statistic=spend_stat,
        spend_test_statistic_name="F" if spend_test == "welch" else "Wald",
        spend_p_value=spend_p,
        spend_is_significant=None if spend_p is None else bool(spend_p < alpha),
        spend_means={
            lbl: float(p.mean()) for lbl, p in zip(labels, positives) if p.size > 0
        },
    )
    return result, warnings


def two_part_sentence(kpi: str, tp: TwoPartResult) -> str:
    """One-sentence summary of the breakdown for the conclusion text."""
    def verdict(sig, p):
        if sig is None:
            return "could not be tested"
        word = "differs" if sig else "does not differ significantly"
        p_txt = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        return f"{word} ({p_txt})"

    return (
        f"Two-part breakdown ({tp.zero_share:.0%} of visitors have zero {kpi}): "
        f"conversion {verdict(tp.conversion_is_significant, tp.conversion_p_value)}; "
        f"{kpi} per buyer {verdict(tp.spend_is_significant, tp.spend_p_value)}."
    )
