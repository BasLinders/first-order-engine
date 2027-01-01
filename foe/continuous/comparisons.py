"""
Each challenger's mean against the control's, on the routes that test sample means: Welch's,
the pooled-variance ANOVA and the Gamma family (docs/dev/derivations/continuous-means.md,
section 10).

Every row holds the unadjusted two-sided p-value of that pair and two-sided 1 - alpha intervals for
the difference and the ratio of the means. With two variants the p-value is the route's own test.

- Welch: t = (m_1 - m_0) / sqrt(v_1 + v_0), v_g = s_g^2 / n_g, with the Welch-Satterthwaite df.
- Pooled: the same with v_g = MSE / n_g, MSE over all variants on N - G df.
- Both: the ratio interval is Fieller's (Fieller 1954) with the t critical value of the
  difference, so it excludes 1 exactly when the difference interval excludes 0, whenever it is
  bounded.
- Gamma: the test is Welch's on the log-means, and the ratio interval is exp of its interval. The
  difference interval is the delta method's: a log-mean with variance v gives the mean m the
  variance m^2 v (per transaction this is s^2 / n, so the interval is Welch's). It can disagree
  with the test near the threshold.
"""

import math

import numpy as np

from foe.continuous.gamma_means import GammaMeansFit
from foe.core.models import MeanComparison, RiskFlag
from foe.stats import oneway
from foe.stats.distributions import t as t_dist
from foe.stats.ratio import fieller_interval


def _control_index(labels: list, control_label: str) -> int:
    if str(control_label) not in labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    return labels.index(str(control_label))


def _welch_df(v1: float, d1: float, v0: float, d0: float) -> float:
    """Welch-Satterthwaite df of v1 + v0; at most one of them may be 0."""
    return (v1 + v0) ** 2 / (v1 ** 2 / d1 + v0 ** 2 / d0)


def _critical(alpha: float, df: float) -> float:
    return float(t_dist.ppf(1.0 - alpha / 2.0, df))


def _row(variant, control, method, alpha, m1, m0, diff, v1, v0, df, p_value) -> MeanComparison:
    """A row on the scale of the means: t interval and Fieller's with the same critical value."""
    crit = _critical(alpha, df)
    half = crit * math.sqrt(v1 + v0)
    ratio = fieller_interval(m1, m0, v1, v0, 0.0, crit)
    return MeanComparison(
        variant=variant, control=control, method=method, confidence_level=1.0 - alpha,
        mean_variant=m1, mean_control=m0, mean_diff=diff,
        ci_low=diff - half, ci_high=diff + half,
        ratio=m1 / m0 if m0 != 0 else math.inf,
        ratio_ci_low=ratio.low, ratio_ci_high=ratio.high, p_value=p_value,
    )


def welch_mean_comparisons(
    labels: list, groups: list, control_label: str, alpha: float = 0.05,
) -> list[MeanComparison]:
    """Welch's t-test of each variant against the control. A pair without variance in either
    variant has no test and raises ValueError."""
    labels = [str(lbl) for lbl in labels]
    c = _control_index(labels, control_label)
    arrs = [np.asarray(g, dtype=float) for g in groups]
    centred = oneway.centred_means(arrs)
    means = [float(a.mean()) for a in arrs]
    v = [float(a.var(ddof=1)) / a.size for a in arrs]
    d = [a.size - 1.0 for a in arrs]
    rows = []
    for i, lbl in enumerate(labels):
        if i == c:
            continue
        res = oneway.welch_from_summaries([centred[c], centred[i]], [
                                          v[c], v[i]], [d[c], d[i]])
        rows.append(_row(
            lbl, labels[c], "welch", alpha, means[i], means[c], float(
                centred[i] - centred[c]),
            v[i], v[c], _welch_df(v[i], d[i], v[c], d[c]), float(min(res.p_value, 1.0)),
        ))
    return rows


def pooled_mean_comparisons(
    labels: list, groups: list, control_label: str, alpha: float = 0.05,
) -> list[MeanComparison]:
    """The t-test of each variant against the control with the ANOVA's pooled variance, on its
    N - G df (two variants: the ANOVA itself)."""
    labels = [str(lbl) for lbl in labels]
    c = _control_index(labels, control_label)
    arrs = [np.asarray(g, dtype=float) for g in groups]
    centred = oneway.centred_means(arrs)
    means = [float(a.mean()) for a in arrs]
    df = float(sum(a.size for a in arrs) - len(arrs))
    mse = float(sum(((a - a.mean()) ** 2).sum() for a in arrs)) / df
    if not mse > 0:
        raise ValueError("The pooled t-test needs a spread within the variants.")
    rows = []
    for i, lbl in enumerate(labels):
        if i == c:
            continue
        v1, v0 = mse / arrs[i].size, mse / arrs[c].size
        diff = float(centred[i] - centred[c])
        p = float(min(2.0 * t_dist.sf(abs(diff) / math.sqrt(v1 + v0), df), 1.0))
        rows.append(_row(lbl, labels[c], "pooled", alpha,
                    means[i], means[c], diff, v1, v0, df, p))
    return rows


def gamma_mean_comparisons(
    fit: GammaMeansFit, control_label: str, alpha: float = 0.05,
) -> list[MeanComparison]:
    """Welch's t-test of each variant's log-mean against the control's (the Gamma route's test):
    the ratio interval from the test, the difference interval by the delta method."""
    c = _control_index(fit.labels, control_label)
    rows = []
    for i, lbl in enumerate(fit.labels):
        if i == c:
            continue
        b1, b0 = float(fit.log_means[i]), float(fit.log_means[c])
        m1, m0 = float(fit.means[i]), float(fit.means[c])
        v1, v0 = float(fit.variances[i]), float(fit.variances[c])
        d1, d0 = float(fit.dfs[i]), float(fit.dfs[c])
        res = oneway.welch_from_summaries([b0, b1], [v0, v1], [d0, d1])
        half_log = _critical(alpha, _welch_df(v1, d1, v0, d0)) * math.sqrt(v1 + v0)
        w1, w0 = m1 * m1 * v1, m0 * m0 * v0
        half = _critical(alpha, _welch_df(w1, d1, w0, d0)) * math.sqrt(w1 + w0)
        rows.append(MeanComparison(
            variant=lbl, control=fit.labels[c], method="gamma", confidence_level=1.0 - alpha,
            mean_variant=m1, mean_control=m0, mean_diff=m1 - m0,
            ci_low=m1 - m0 - half, ci_high=m1 - m0 + half,
            ratio=m1 / m0,
            ratio_ci_low=math.exp(b1 - b0 - half_log), ratio_ci_high=math.exp(b1 - b0 + half_log),
            p_value=float(min(res.p_value, 1.0)),
        ))
    return rows


def unbounded_flags(rows: list[MeanComparison]) -> list[RiskFlag]:
    """relative_interval_unbounded when a row's ratio has no bounded interval."""
    if any(math.isinf(r.ratio_ci_low) for r in rows):
        return [RiskFlag.RELATIVE_INTERVAL_UNBOUNDED]
    return []


__all__ = ["gamma_mean_comparisons", "pooled_mean_comparisons", "unbounded_flags",
           "welch_mean_comparisons"]
