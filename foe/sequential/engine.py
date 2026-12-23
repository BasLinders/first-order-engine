import numpy as np
import pandas as pd
from foe.core.input_hash import Column, input_hash, numeric
from foe.core.models.common import AlternativeHypothesis
from foe.core.models.settings import Correction, echo
from foe.core.models.trajectory import SequentialLook, SequentialTrajectory
from foe.stats.distributions import norm
from foe.sequential.inference import always_valid
from typing import Any, Dict, List, Optional, Tuple, Union
from enum import Enum


# Inherit from str to ensure clean JSON serialization over APIs
class TestType(str, Enum):
    ONE_SAMPLE = "one_sample"
    MULTI_SAMPLE = "multi_sample"


class SequentialEngine:
    """
    Core engine for Mixture Sequential Probability Ratio Testing (mSPRT).

    The statistic is the mixture likelihood ratio of Johari, Pekelis & Walsh,
    *Always valid inference: bringing sequential analysis to A/B testing*
    (arXiv:1512.04922), eq. (7), with a normal mixing distribution of variance tau on the
    difference, and the upper boundary 1/alpha of their eq. (8). For binomial data the
    variance is plugged in, so the false-positive guarantee is approximate; the calibration
    suite (tests/calibration/test_msprt.py) measures it. The lower (futility) boundary
    log(beta) is FOE's own addition and has no error guarantee below the MDE.

    Each look also reports the always-valid p-value of their Theorem 1, the running minimum of
    1 / Lambda, and the always-valid interval of their Proposition 1 for the difference, the LLR
    inverted at the restricted rates and intersected over the looks so far (roadmap C1.17,
    docs/dev/derivations/sequential-p-values.md, section 2).
    """

    # ------------------------------------------------------------------ #
    #  Parameter helpers                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def derive_tau_from_mde(mde: float) -> float:
        r"""
        Derives the mSPRT mixing parameter tau from the minimum detectable effect.

        The calibration \(\tau = \mathrm{MDE}^2\) aligns the mixing distribution
        with the expected effect size and is the single biggest lever on
        statistical power. A tau that is too large relative to the true effect
        silently degrades power; a tau derived from the actual MDE keeps the
        test optimally sensitive.

        Args:
            mde: Minimum detectable effect as an absolute difference in conversion
                 rate (e.g. 0.02 for a 2 pp lift).

        Returns:
            tau: The mixing parameter to pass to LLR and power calculations.
        """
        if mde <= 0:
            raise ValueError("MDE must be a positive absolute effect size.")
        return float(mde ** 2)

    @staticmethod
    def calculate_boundaries(
        alpha: float, beta: float, num_variants: int = 1
    ) -> Tuple[float, float]:
        """
        Calculates mSPRT stopping boundaries.

        The upper boundary applies a Bonferroni correction when num_variants > 1,
        raising the bar to control the family-wise false positive rate across all
        simultaneously running variants.
        """
        upper = np.log(num_variants / alpha)
        lower = np.log(beta)
        return upper, lower

    # ------------------------------------------------------------------ #
    #  Core statistical calculations                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def calculate_llr_vectorized(
        n_var: np.ndarray,
        x_var: np.ndarray,
        n_ctrl: Optional[np.ndarray] = None,
        x_ctrl: Optional[np.ndarray] = None,
        tau: float = 0.0004,
        fixed_baseline_cr: Optional[float] = None
    ) -> np.ndarray:
        """
        Vectorized LLR calculation.
        Expects raw numpy arrays of cumulative counts.
        """
        llr = np.zeros_like(x_var, dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):

            if fixed_baseline_cr is not None:
                # ONE-SAMPLE: variance under the null using the fixed baseline
                valid_mask = n_var > 0
                p_base = fixed_baseline_cr
                p_var = x_var / np.maximum(n_var, 1)
                variance = (p_base * (1 - p_base)) / np.maximum(n_var, 1)
                diff = p_var - p_base

            else:
                # MULTI-SAMPLE: pooled variance of the difference
                if n_ctrl is None or x_ctrl is None:
                    raise ValueError("Multi-sample test requires Control arrays.")

                valid_mask = (n_ctrl > 0) & (n_var > 0)
                p_ctrl = x_ctrl / np.maximum(n_ctrl, 1)
                p_var = x_var / np.maximum(n_var, 1)
                n_total = np.maximum(n_ctrl + n_var, 1)
                p_pool = (x_ctrl + x_var) / n_total
                variance = (
                    p_pool
                    * (1 - p_pool)
                    * (1.0 / np.maximum(n_ctrl, 1) + 1.0 / np.maximum(n_var, 1))
                )
                diff = p_var - p_ctrl

            variance = np.where(variance <= 0, np.nan, variance)
            calc = 0.5 * (
                np.log(variance / (variance + tau))
                + ((diff * diff) / variance) * (tau / (variance + tau))
            )
            llr = np.where(valid_mask & ~np.isnan(calc), calc, 0.0)

        return llr

    @staticmethod
    def calculate_instantaneous_power_vectorized(
        n_var: np.ndarray,
        p0: Union[float, np.ndarray],
        mde: float,
        alpha: float,
        n_ctrl: Optional[np.ndarray] = None
    ) -> np.ndarray:
        r"""
        Estimates statistical power at each data point using a fixed-horizon
        normal approximation.

        For one-sample tests (n_ctrl=None), variance is computed from the H1
        proportion p0 + mde. For multi-sample tests, variance of the difference accounts
        for both group sizes using the H1 proportions, which is more accurate than
        the pooled-null approximation.

        Important: mSPRT power is structurally lower than this estimate due to
        the always-valid guarantee. Treat the output as an optimistic upper bound —
        useful as a directional signal, not a guarantee.

        Args:
            n_var:   Cumulative variant visitors at each time point.
            p0:      Baseline conversion rate — scalar for one-sample, or a
                     per-row array (observed control CR) for multi-sample.
            mde:     Minimum detectable effect (absolute). Derived from tau via
                     \(\sqrt{\tau}\) when called from process_test_trajectory.
            alpha:   Significance level (one-sided).
            n_ctrl:  Cumulative control visitors — required for multi-sample.

        Returns:
            power: Array of estimated power values in [0, 1], one per row.
        """
        n_var = np.maximum(n_var.astype(float), 1)
        p0 = np.clip(p0, 0.001, 0.999)
        p1 = np.clip(p0 + mde, 0.001, 0.999)
        z_alpha = norm.ppf(1 - alpha)

        if n_ctrl is None:
            # One-sample: variance under H1 using the alternative proportion
            se = np.sqrt(p1 * (1 - p1) / n_var)
        else:
            n_ctrl = np.maximum(n_ctrl.astype(float), 1)
            # Two-sample: variance of the difference under H1
            se = np.sqrt(p0 * (1 - p0) / n_ctrl + p1 * (1 - p1) / n_var)

        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.where(se <= 0, np.nan, se)
            z_power = mde / se - z_alpha
            power = norm.cdf(np.where(np.isnan(z_power), -np.inf, z_power))

        return np.where(np.isnan(power), 0.0, power)

    # ------------------------------------------------------------------ #
    #  Projection and inference helpers                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def conditional_power_check(
        current_llr: float,
        upper_bound: float,
        total_visitors: int,
        max_visitors: int
    ) -> Dict[str, Union[bool, float]]:
        """
        Projects whether the test can reach significance before the visitor cap.
        Returns can_recover and projected_llr at cap.
        """
        if total_visitors == 0:
            return {"can_recover": True, "projected_llr": 0.0}

        remaining = max_visitors - total_visitors

        if remaining <= 0:
            return {
                "can_recover": current_llr >= upper_bound,
                "projected_llr": current_llr
            }

        llr_per_visitor = current_llr / total_visitors
        projected_llr = current_llr + (llr_per_visitor * remaining)

        return {
            "can_recover": projected_llr >= upper_bound,
            "projected_llr": round(projected_llr, 4)
        }

    @staticmethod
    def estimate_remaining_time(
        current_llr: float,
        upper_bound: float,
        total_visitors: int,
        days_elapsed: int
    ) -> Dict[str, Union[float, int]]:
        """
        Predicts the additional visitors and days needed to reach significance
        based on linear LLR velocity: 0 once the upper bound is reached, inf
        when the LLR is not growing.
        """
        if current_llr >= upper_bound:
            # Already significant: nothing left to collect.
            return {"est_visitors_needed": 0, "est_days_needed": 0.0}
        if current_llr <= 0 or days_elapsed <= 0:
            return {"est_visitors_needed": np.inf, "est_days_needed": np.inf}

        avg_daily_vis = total_visitors / days_elapsed
        llr_per_visitor = current_llr / total_visitors
        remaining_llr = upper_bound - current_llr

        if llr_per_visitor <= 0:
            return {"est_visitors_needed": np.inf, "est_days_needed": np.inf}

        est_vis = remaining_llr / llr_per_visitor
        est_days = est_vis / avg_daily_vis

        return {
            "est_visitors_needed": round(est_vis),
            "est_days_needed": round(est_days, 1)
        }

    @staticmethod
    def generate_sequential_conclusion(
        variant_name: str,
        current_llr: float,
        upper_bound: float,
        lower_bound: float,
        days_elapsed: int,
        observed_diff: Optional[float] = None,
    ) -> str:
        r"""
        Evaluates the current LLR against the stopping boundaries and generates
        a definitive, UI-agnostic status string.

        The mSPRT statistic is two-sided (it depends on \(\Delta^2\), the squared
        difference), so crossing
        the upper boundary means the variant differs from control in either
        direction. `observed_diff` (variant minus control, e.g. the row's
        `observed_diff` column) sets the direction. Without it, the conclusion
        reports significance but does not claim a winner. As in the trajectory
        status, a winner needs a positive difference.

        The lower (futility) boundary log(beta) means only that the data favour no
        difference over the mixture by a factor 1/beta. It does not rule out an effect
        smaller than the MDE: in simulation, with a true gain of a quarter of the MDE, up to
        40% of trajectories stop there first (calibration suite, roadmap C1.3). The text
        says so.
        """
        if current_llr >= upper_bound:
            if observed_diff is None:
                return (
                    f"Significant difference: '{variant_name}' has crossed the upper "
                    f"significance boundary after {days_elapsed} days. The direction "
                    "is given by the observed difference."
                )
            if not observed_diff > 0:
                return (
                    f"Significant loss: '{variant_name}' has crossed the upper "
                    f"significance boundary after {days_elapsed} days with a negative "
                    "observed difference: it converts worse than the control. The test "
                    "can stop here with its error rate kept."
                )
            return (
                f"Significant gain: '{variant_name}' has crossed the upper "
                f"significance boundary after {days_elapsed} days with a positive "
                "observed difference: it converts better than the control. The test "
                "can stop here with its error rate kept."
            )
        elif current_llr <= lower_bound:
            return (
                f"Futility reached: '{variant_name}' has crossed the lower boundary after "
                f"{days_elapsed} days. The data favour no difference over a difference of the "
                "size the test was set up to detect (its MDE). A smaller effect, positive or "
                "negative, is not ruled out; stopping now gives up on detecting it."
            )
        else:
            return (
                f"Test running: '{variant_name}' is currently between the decision boundaries "
                f"(LLR: {current_llr:.2f}). The test continues until a boundary is crossed "
                "or the maximum sample size is reached."
            )

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _assign_status(
        merged: pd.DataFrame,
        upper: float,
        lower: float,
        visitors_col: str,
        max_visitors: Optional[int]
    ) -> np.ndarray:
        """
        Assigns a status label to each row based on LLR position, the sign of
        the observed difference, and the visitor cap.

        The mSPRT statistic is two-sided, so an upper-boundary crossing is a
        'winner' only when the variant is ahead of control; a crossing with
        the variant behind is 'significant_loss'. 'loser' stays the futility
        (lower-boundary) label.
        """
        crossed = merged["llr"] >= upper
        base = np.where(
            crossed & (merged["observed_diff"] > 0), "winner",
            np.where(
                crossed, "significant_loss",
                np.where(merged["llr"] <= lower, "loser", "continue")
            )
        )
        if max_visitors is not None:
            return np.where(
                merged[visitors_col] >= max_visitors,
                np.where(base == "continue", "cap_reached", base),
                base
            )
        return base

    # ------------------------------------------------------------------ #
    #  Orchestration                                                     #
    # ------------------------------------------------------------------ #

    def process_test_trajectory(
        self,
        df: pd.DataFrame,
        test_type: TestType,
        tau: float,
        alpha: float,
        beta: float,
        num_variants: int = 1,
        baseline_cr: Optional[float] = None,
        max_visitors: Optional[int] = None,
        control_group_name: str = "Control",
        look_id: Optional[str] = None,
    ) -> List[SequentialTrajectory]:
        """
        Mixture sequential test (mSPRT) of each challenger at every date.

        Expects columns ['measurement_date', 'variant_name', 'visitors', 'conversions'], with
        cumulative counts. Each challenger is compared with the control (or with
        ``baseline_cr`` in a one-sample test). ``look_id`` is echoed in analysis_settings;
        an always-valid test may be looked at any number of times, so it adds no flag.

        Returns:
            trajectories (list[SequentialTrajectory]): One per challenger, in order of
                first appearance, with one look per date (date order). Each look has the
                cumulative counts (control_* None in a one-sample test) and:

                - llr: log of the mixture likelihood ratio.
                - upper_bound: success boundary log(num_variants / alpha) (Bonferroni).
                - lower_bound: futility boundary log(beta).
                - observed_diff: challenger rate minus control rate (or minus baseline_cr); its
                  sign gives the direction.
                - power: approximate power (fixed-horizon approximation, optimistic).
                - est_beta: 1 - power.
                - status: winner, significant_loss, loser (futility), continue or cap_reached
                  (max_visitors reached, challenger visitors).
                - always_valid_p_value: min(1, min over looks so far of exp(-llr)), unadjusted:
                  at most alpha / num_variants exactly when a look so far crossed upper_bound.
                - ci_diff_low, ci_diff_high: the always-valid interval for observed_diff's
                  estimand at level 1 - alpha / num_variants, {theta : llr(theta) <
                  upper_bound} intersected over the looks so far, with the variance at the
                  restricted rates (at theta = 0 the test's own); it excludes 0 exactly when a
                  look so far crossed. If the intersection is empty (the effect changed during
                  the test), the look's own interval. Within [-1, 1] (one sample: [-baseline_cr,
                  1 - baseline_cr]).

                analysis_settings: alpha, alpha_per_comparison (alpha / num_variants),
                correction, alternative (two-sided: the statistic depends on the squared
                difference), tau, type_ii_error (beta), max_visitors, baseline_rate and
                input_hash (challenger and look index with the cumulative counts, in date
                order). The same on every trajectory.

        Raises:
            ValueError: If df is empty or has no challenger, a two-sample df has no control
                rows, or a one-sample test has no baseline_cr.
        """
        frames = challenger_frames(df, test_type, control_group_name, baseline_cr)
        two_sample = TestType(test_type) == TestType.MULTI_SAMPLE

        # MDE is derived from tau via the calibration convention tau = MDE².
        # This inversion ensures the power estimate is always consistent with
        # the sensitivity the test was configured for.
        mde = float(np.sqrt(tau))
        upper, lower = self.calculate_boundaries(alpha, beta, num_variants)
        settings = echo(
            trajectory_hash(frames),
            look_id=look_id,
            alpha=float(alpha),
            alpha_per_comparison=float(alpha) / num_variants,
            correction=Correction.BONFERRONI if num_variants > 1 else Correction.NONE,
            alternative=AlternativeHypothesis.TWO_SIDED,
            tau=float(tau),
            type_ii_error=float(beta),
            max_visitors=max_visitors,
            baseline_rate=None if two_sample else float(baseline_cr),
        )

        results = []
        for variant, frame in frames:
            n_var = frame["visitors"].to_numpy(dtype=float)
            x_var = frame["conversions"].to_numpy(dtype=float)
            if two_sample:
                n_ctrl = frame["control_visitors"].to_numpy(dtype=float)
                x_ctrl = frame["control_conversions"].to_numpy(dtype=float)
                llr = self.calculate_llr_vectorized(
                    n_var=n_var, x_var=x_var, n_ctrl=n_ctrl, x_ctrl=x_ctrl, tau=tau
                )
                observed_diff = np.where(
                    (n_var > 0) & (n_ctrl > 0),
                    x_var / np.maximum(n_var, 1) - x_ctrl / np.maximum(n_ctrl, 1),
                    0.0,
                )
                # Per-row baseline: observed control CR at each date
                p0 = np.where(n_ctrl > 0, x_ctrl / np.maximum(n_ctrl, 1), 0.1)
                power = self.calculate_instantaneous_power_vectorized(
                    n_var=n_var, p0=p0, mde=mde, alpha=alpha, n_ctrl=n_ctrl
                )
            else:
                llr = self.calculate_llr_vectorized(
                    n_var=n_var, x_var=x_var, tau=tau, fixed_baseline_cr=baseline_cr
                )
                observed_diff = np.where(
                    n_var > 0, x_var / np.maximum(n_var, 1) - baseline_cr, 0.0
                )
                power = self.calculate_instantaneous_power_vectorized(
                    n_var=n_var, p0=baseline_cr, mde=mde, alpha=alpha, n_ctrl=None
                )
            p_value, ci = always_valid(llr, frame, tau, upper, baseline_cr, two_sample)
            status = self._assign_status(
                pd.DataFrame(
                    {"llr": llr, "observed_diff": observed_diff, "visitors": n_var}
                ),
                upper, lower, "visitors", max_visitors,
            )
            looks = [
                SequentialLook(
                    **counts,
                    llr=float(llr[i]),
                    upper_bound=float(upper),
                    lower_bound=float(lower),
                    observed_diff=float(observed_diff[i]),
                    power=float(power[i]),
                    est_beta=float(1.0 - power[i]),
                    status=status[i],
                    always_valid_p_value=float(p_value[i]),
                    ci_diff_low=float(ci[i][0]),
                    ci_diff_high=float(ci[i][1]),
                )
                for i, counts in enumerate(look_counts(frame))
            ]
            results.append(SequentialTrajectory(
                variant_name=variant,
                control_name=control_group_name if two_sample else None,
                baseline_cr=None if two_sample else float(baseline_cr),
                looks=looks,
                risk_flags=[],
                analysis_settings=settings,
            ))
        return results


_COUNT_COLUMNS = ("visitors", "conversions", "control_visitors", "control_conversions")


def challenger_frames(
    df: pd.DataFrame,
    test_type: "TestType",
    control_group_name: str,
    baseline_cr: Optional[float],
) -> List[Tuple[Any, pd.DataFrame]]:
    """
    The cumulative counts of each challenger, one row per date in date order: columns
    measurement_date, visitors, conversions and, in a two-sample test, control_visitors and
    control_conversions (dates the challenger or control has not reached yet are filled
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
        ctrl = df[df["variant_name"] == control_group_name].set_index("measurement_date")
        ctrl = ctrl[["visitors", "conversions"]].rename(
            columns={"visitors": "control_visitors", "conversions": "control_conversions"}
        )
        for variant in variants:
            var = df[df["variant_name"] == variant].set_index("measurement_date")
            merged = var[["visitors", "conversions"]].join(ctrl, how="outer")
            merged = merged.sort_index().ffill().fillna(0).reset_index()
            frames.append((variant, merged))
    else:
        for variant in variants:
            merged = df[df["variant_name"] == variant][
                ["measurement_date", "visitors", "conversions"]
            ].reset_index(drop=True)
            frames.append((variant, merged))
    return frames


def trajectory_hash(frames: List[Tuple[Any, pd.DataFrame]]) -> str:
    """
    input_hash of a trajectory call: one row per challenger and look (challenger index,
    look index, the cumulative counts), in challenger and date order. Labels and dates are
    excluded; their order is kept.
    """
    arm, look = [], []
    counts: Dict[str, List[float]] = {c: [] for c in _COUNT_COLUMNS}
    for k, (_, frame) in enumerate(frames):
        arm += [k] * len(frame)
        look += list(range(len(frame)))
        for c in _COUNT_COLUMNS:
            counts[c] += (frame[c].tolist() if c in frame else [np.nan] * len(frame))
    columns: List[Column] = [numeric("arm", arm), numeric("look", look)]
    columns += [numeric(c, counts[c]) for c in _COUNT_COLUMNS]
    return input_hash(columns, sort_rows=False)


def look_counts(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    """The date and counts of each row, as look fields."""
    two_sample = "control_visitors" in frame
    out = []
    for row in frame.to_dict("records"):
        look = {
            "measurement_date": row["measurement_date"],
            "visitors": row["visitors"],
            "conversions": row["conversions"],
        }
        if two_sample:
            look["control_visitors"] = row["control_visitors"]
            look["control_conversions"] = row["control_conversions"]
        out.append(look)
    return out
