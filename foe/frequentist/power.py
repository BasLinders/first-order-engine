"""
Power at a pre-specified effect (MDE).

Power is evaluated at an effect size fixed BEFORE looking at the
result, never at the observed difference. "Observed power" is a
one-to-one function of the p-value (power = 0.5 exactly at p = alpha),
so it adds no information: it is inflated for significant results
(winner's curse) and mechanically low for flat ones, which would make
the false-positive / false-negative risks (foe.frequentist.decision_risk)
circular.
"""

from typing import Optional

import numpy as np

from foe.core.models import AlternativeHypothesis
from foe.stats.distributions import norm


def _alternative_rate(
    baseline_rate: float, mde_relative: float, alternative: AlternativeHypothesis
) -> float:
    """
    Challenger rate under H1 for a relative MDE. The effect points in the
    tested direction: a decrease for LESS, an increase otherwise.
    """
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError(
            f"baseline_rate must be strictly between 0 and 1, got {baseline_rate}."
        )
    if mde_relative <= 0:
        raise ValueError(
            "mde_relative must be a positive relative effect (e.g. 0.05 for 5%); "
            f"got {mde_relative}. The direction follows `alternative`."
        )
    sign = -1.0 if alternative == AlternativeHypothesis.LESS else 1.0
    p_alt = baseline_rate * (1.0 + sign * mde_relative)
    if not 0.0 < p_alt < 1.0:
        raise ValueError(
            f"baseline_rate={baseline_rate} with mde_relative={mde_relative} "
            f"implies a challenger rate of {p_alt:.4f}, outside (0, 1)."
        )
    return p_alt


def calculate_analytical_power(
    baseline_rate: float,
    n_ctrl: int,
    n_chal: int,
    mde_relative: float,
    alpha: float,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    reduction_factor: float = 1.0,
) -> float:
    r"""
    Closed-form power of run_synthesis's test to detect a pre-specified
    relative effect `mde_relative` (same convention as the pretest module,
    e.g. 0.05 = 5% relative lift).

    Uses the same \(\varphi\)-scaled unpooled SE as run_synthesis, evaluated
    at the rates under \(H_1\) (\(p_0\) vs \(p_0 (1 \pm \text{MDE})\)).
    Two-sided power includes both rejection tails.

    Args:
        baseline_rate:    Control conversion rate. A planned rate, or the
                          observed control rate (the control is not subject
                          to the winner's curse).
        n_ctrl:           Control sample size.
        n_chal:           Challenger sample size.
        mde_relative:     Effect size the test should detect, fixed in
                          advance. Never the observed lift.
        alpha:            The per-comparison alpha actually used for the
                          decision: Dunnett's level for A/B/n, as in
                          run_synthesis (see apply_dunnett).
        alternative:      Test direction.
        reduction_factor: \(\varphi\), as on ExperimentInput.
    """
    if n_ctrl <= 0 or n_chal <= 0:
        return 0.0
    p_alt = _alternative_rate(baseline_rate, mde_relative, alternative)
    se = (
        reduction_factor
        * (
            baseline_rate * (1 - baseline_rate) / n_ctrl
            + p_alt * (1 - p_alt) / n_chal
        )
    ) ** 0.5
    z_delta = abs(p_alt - baseline_rate) / se

    if alternative == AlternativeHypothesis.TWO_SIDED:
        z_alpha = norm.ppf(1 - alpha / 2)
        return float(norm.cdf(z_delta - z_alpha) + norm.cdf(-z_delta - z_alpha))
    z_alpha = norm.ppf(1 - alpha)
    return float(norm.cdf(z_delta - z_alpha))


def run_vectorized_bootstrap_power(
    baseline_rate: float,
    n_ctrl: int,
    n_chal: int,
    mde_relative: float,
    alpha: float = 0.05,
    n_bootstraps: int = 10000,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    use_pooled_se: bool = False,
    random_state: Optional[int] = None,
) -> float:
    r"""
    Simulation-based power to detect a pre-specified relative effect, as a
    cross-check on calculate_analytical_power at small samples where the
    normal approximation is loose. Simulates conversion COUNTS from
    \(\mathrm{Binomial}(n_{\text{ctrl}}, p_0)\) and
    \(\mathrm{Binomial}(n_{\text{chal}}, p_0 (1 \pm \text{MDE}))\), with
    \(p_0\) the baseline_rate, and reports the share of simulated tests that
    reject at `alpha`.

    Arguments as in calculate_analytical_power. `alpha` should be the
    per-comparison alpha of the A/B/n test (Dunnett's level for run_synthesis).

    Defaults to the unpooled SE, matching run_synthesis. `use_pooled_se=True`
    gives the textbook pooled statistic instead. Does not apply a
    reduction_factor (it simulates pure binomial sampling); under
    overdispersion use calculate_analytical_power.
    """
    if n_ctrl <= 0 or n_chal <= 0:
        return 0.0
    p_alt = _alternative_rate(baseline_rate, mde_relative, alternative)
    ctrl_n, chal_n = n_ctrl, n_chal

    rng = np.random.default_rng(random_state)
    sim_ctrl_convs = rng.binomial(n=ctrl_n, p=baseline_rate, size=n_bootstraps)
    sim_chal_convs = rng.binomial(n=chal_n, p=p_alt, size=n_bootstraps)

    means_ctrl = sim_ctrl_convs / ctrl_n
    means_chal = sim_chal_convs / chal_n

    epsilon = 1e-9
    if use_pooled_se:
        p_pooled = (sim_ctrl_convs + sim_chal_convs) / (ctrl_n + chal_n)
        se = np.sqrt(
            p_pooled * (1 - p_pooled) * (1 / ctrl_n + 1 / chal_n) + epsilon
        )
    else:
        se = np.sqrt(
            means_ctrl * (1 - means_ctrl) / ctrl_n
            + means_chal * (1 - means_chal) / chal_n
            + epsilon
        )

    z_stats = (means_chal - means_ctrl) / se

    if alternative == AlternativeHypothesis.GREATER:
        p_values = norm.sf(z_stats)
    elif alternative == AlternativeHypothesis.LESS:
        p_values = norm.cdf(z_stats)
    else:
        p_values = 2 * norm.sf(np.abs(z_stats))

    return float(np.mean(p_values < alpha))
