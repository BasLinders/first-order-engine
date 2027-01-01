"""
Group-sequential design (GSD) for conversion experiments: Lan-DeMets error spending with
boundaries computed by recursive numerical integration (foe.stats.group_sequential). Derivation:
docs/dev/derivations/group-sequential-boundaries.md.
"""

import math
from typing import List, Optional

import numpy as np
import pandas as pd

from foe.core.models import AlternativeHypothesis
from foe.core.models.sequential_options import GSDSpendingMethod
from foe.core.models.settings import Correction, echo
from foe.core.models.trajectory import (
    GroupSequentialLook,
    GroupSequentialMeanTrajectory,
    GroupSequentialTrajectory,
)
from foe.sequential.frames import (
    TestType,
    challenger_frames,
    look_counts,
    trajectory_hash,
)
from foe.sequential.inference import repeated_interval, repeated_p
from foe.sequential.means import gsd_mean_trajectories
from foe.frequentist.flags import is_sparse
from foe.core.models.flags import RiskFlag
from foe.stats.group_sequential import (
    ErrorSpendingBoundary,
    obrien_fleming_spent,
    pocock_spent,
)
from foe.stats.score import one_sample_score_z, two_sample_score_z

# A row is a new look only when the information has grown by at least this fraction since the
# last look (or when it is the final look). Smaller steps add almost no information and would
# need a very fine integration grid; such a row keeps the last look's boundary and status.
MIN_INFORMATION_GROWTH = 1e-3


class GSDEngine:
    """
    Group-sequential tests on cumulative conversion counts, with Lan-DeMets error spending.

    Every row (date) with enough new information is a look. Its boundary spends only the alpha
    added since the previous look, given that no earlier look crossed, so the overall type I
    error is alpha however many looks there are.
    """

    @staticmethod
    def lan_demets_alpha_spent(
        alpha: float,
        t: float,
        method: GSDSpendingMethod,
        alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
    ) -> float:
        """
        Cumulative type I error spent at information fraction t (clamped to [0, 1]).

        One-sided ("greater" / "less"): the spending function at level alpha. Two-sided: the
        one-sided function at alpha / 2 on each side, so 2 * f(t; alpha / 2) in total, the
        published two-sided form. For Pocock-type both forms are alpha * log(1 + (e - 1) t).
        """
        if method == GSDSpendingMethod.OBRIEN_FLEMING:
            spend = obrien_fleming_spent
        elif method == GSDSpendingMethod.POCOCK:
            spend = pocock_spent
        else:
            raise ValueError(f"Unsupported GSD spending method: {method}")
        if AlternativeHypothesis(alternative) == AlternativeHypothesis.TWO_SIDED:
            return 2.0 * spend(t, alpha / 2.0)
        return spend(t, alpha)

    @staticmethod
    def calculate_gsd_z_score_vectorized(
        n_var: np.ndarray,
        x_var: np.ndarray,
        n_ctrl: Optional[np.ndarray] = None,
        x_ctrl: Optional[np.ndarray] = None,
        fixed_baseline_cr: Optional[float] = None
    ) -> np.ndarray:
        """
        The test statistic at each look: the skewness-corrected score Z of Laud (2017),
        eq. (3), for cumulative counts (foe.stats.score).

        Two samples (challenger minus control): the rate-difference score at H0: equal rates,
        with the pooled rate and the factor N / (N - 1) in the variance (Laud, Appendix A.1).
        One sample (``fixed_baseline_cr``): the single-rate score at H0: p = baseline
        (Appendix A.4). The correction removes the skew of the binomial score, which made
        one-sided tests with unequal arms, and one-sample tests, exceed alpha (roadmap C1.9).
        An empty arm, or no variance (rate 0 or 1), gives 0.
        """
        if fixed_baseline_cr is not None:
            return one_sample_score_z(x_var, n_var, fixed_baseline_cr)
        if n_ctrl is None or x_ctrl is None:
            raise ValueError("Multi-sample test requires Control arrays.")
        return two_sample_score_z(x_var, n_var, x_ctrl, n_ctrl)

    def _evaluate(
        self,
        n_var: np.ndarray,
        n_ctrl: Optional[np.ndarray],
        z_score: np.ndarray,
        alpha: float,
        max_visitors: int,
        spending_method: GSDSpendingMethod,
        alternative: AlternativeHypothesis,
    ) -> dict:
        """Boundary, alpha spent and status for each row of one challenger, in date order."""
        n_var = np.asarray(n_var, dtype=float)
        if n_ctrl is None:
            total = n_var
            info = n_var.copy()
        else:
            n_ctrl = np.asarray(n_ctrl, dtype=float)
            total = n_var + n_ctrl
            with np.errstate(divide="ignore"):
                info = np.where(
                    (n_var > 0) & (n_ctrl > 0), 1.0 / (1.0 / n_var + 1.0 / n_ctrl), 0.0
                )
        t = np.minimum(total / max_visitors, 1.0)

        two_sided = alternative == AlternativeHypothesis.TWO_SIDED
        sign = -1.0 if alternative == AlternativeHypothesis.LESS else 1.0
        rec = ErrorSpendingBoundary(sides=2 if two_sided else 1)

        last_info, spent, bound, status, done = 0.0, 0.0, math.inf, "continue", False
        spent_col: List[float] = []
        bound_col: List[float] = []
        status_col: List[str] = []
        look_col: List[int] = []  # the row of the last look evaluated (-1: none yet)
        looks: List[int] = []
        for i in range(len(info)):
            if not done:
                if info[i] < last_info * (1.0 - 1e-12):
                    raise ValueError(
                        "Cumulative visitors decrease between dates; GSD needs cumulative counts."
                    )
                final = t[i] >= 1.0
                grew = info[i] >= last_info * (1.0 + MIN_INFORMATION_GROWTH)
                if info[i] > last_info and (grew or final):
                    spent = self.lan_demets_alpha_spent(
                        alpha, float(t[i]), spending_method, alternative
                    )
                    bound = rec.add_look(float(info[i]), spent)
                    last_info = float(info[i])
                    looks.append(i)
                    stat = abs(z_score[i]) if two_sided else sign * z_score[i]
                    if stat >= bound:
                        status, done = "significant", True
                    elif final:
                        status, done = "cap_reached", True
                    else:
                        status = "continue"
            spent_col.append(spent)
            bound_col.append(bound)
            status_col.append(status)
            look_col.append(looks[-1] if looks else -1)
        p = 1.0
        if looks:
            last = looks[-1]
            p = repeated_p(
                [float(info[i]) for i in looks],
                [float(t[i]) for i in looks],
                lambda a, s: self.lan_demets_alpha_spent(
                    a, s, spending_method, alternative),
                float(abs(z_score[last]) if two_sided else sign * z_score[last]),
                2 if two_sided else 1,
                alpha,
                status_col[-1] == "significant",
            )
        return {
            "information_fraction": t,
            "alpha_spent": spent_col,
            "z_bound": bound_col,
            "status": status_col,
            "look": look_col,
            "repeated_p_value": p,
        }

    def process_test_trajectory(
        self,
        df: pd.DataFrame,
        test_type: TestType,
        alpha: float,
        max_visitors: int,
        spending_method: GSDSpendingMethod = GSDSpendingMethod.OBRIEN_FLEMING,
        baseline_cr: Optional[float] = None,
        control_group_name: str = "Control",
        alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
        look_id: Optional[str] = None,
    ) -> List[GroupSequentialTrajectory]:
        """
        Group-sequential evaluation of cumulative counts, one trajectory per challenger.

        Expects columns ['measurement_date', 'variant_name', 'visitors', 'conversions'], with
        cumulative counts. Each challenger is compared with the control (or with
        ``baseline_cr`` in a one-sample test) at the Sidak level 1 - (1 - alpha)^(1/m) for m
        challengers. ``look_id`` is echoed in analysis_settings.

        Looks and information. Every date is a look once its information has grown by at
        least 0.1% since the previous look: n_var * n_ctrl / (n_var + n_ctrl) for two samples,
        n_var for one sample. The spending time is t = min(visitors / max_visitors, 1), with
        both arms' visitors in the two-sample case. The first date with t = 1 is the final look
        and spends what is left. A row that is not a new look, and every row after the test has
        stopped, repeats the last look's boundary, alpha spent and status.

        Returns:
            trajectories (list[GroupSequentialTrajectory]): One per challenger, in order
                of first appearance, with one look per date (date order). Each look has
                the cumulative counts (control_* None in a one-sample test) and:

                - information_fraction: spending time t.
                - z_score: skewness-corrected score Z (challenger minus control or baseline),
                  the statistic compared with z_bound.
                - alpha_spent: cumulative alpha spent by the last look (both sides together for
                  a two-sided test).
                - z_bound: the look's boundary c on the z scale: reject when |z| >= c
                  (two-sided), z >= c ("greater") or z <= -c ("less"); inf before the first
                  alpha is spent.
                - status: significant (final once reached), cap_reached (the final look did not
                  cross) or continue.

                risk_flags: sparse_conversions when, at the last look, an arm (or the
                challenger of a one-sample test) has fewer than 5 conversions or 5
                non-conversions; the normal approximation is then least reliable.

                analysis_settings: alpha, alpha_per_comparison (Sidak level), correction,
                alternative, max_visitors, spending_function, baseline_rate and input_hash
                (challenger and look index with the cumulative counts, in date order). The same
                on every trajectory.

        The statistic is the skewness-corrected score (``calculate_gsd_z_score_vectorized``,
        roadmap C1.9), so one-sided tests keep alpha with unequal arms. One-sample tests keep it on
        average; with few expected conversions their rate swings around alpha as the sample size
        changes (docs/dev/derivations/two-proportion-skewness.md, sections 4-5).
        Calibration: tests/calibration/test_gsd.py.

        Raises:
            ValueError: If max_visitors <= 0, df is empty or has no challenger, a two-sample
                df has no control rows, a one-sample test has no baseline_cr, or cumulative
                counts decrease.
        """
        if max_visitors <= 0:
            raise ValueError("max_visitors must be positive.")
        alternative = AlternativeHypothesis(alternative)
        spending_method = GSDSpendingMethod(spending_method)
        frames = challenger_frames(df, test_type, control_group_name, baseline_cr)
        two_sample = TestType(test_type) == TestType.MULTI_SAMPLE
        m = len(frames)
        level = 1.0 - (1.0 - alpha) ** (1.0 / m) if m > 1 else alpha
        settings = echo(
            trajectory_hash(frames),
            look_id=look_id,
            alpha=float(alpha),
            alpha_per_comparison=float(level),
            correction=Correction.SIDAK if m > 1 else Correction.NONE,
            alternative=alternative,
            max_visitors=int(max_visitors),
            spending_function=spending_method,
            baseline_rate=None if two_sample else float(baseline_cr),
        )

        results = []
        for variant, frame in frames:
            n_var = frame["visitors"].to_numpy(dtype=float)
            if two_sample:
                n_ctrl = frame["control_visitors"].to_numpy(dtype=float)
                z_score = self.calculate_gsd_z_score_vectorized(
                    n_var=n_var,
                    x_var=frame["conversions"].to_numpy(dtype=float),
                    n_ctrl=n_ctrl,
                    x_ctrl=frame["control_conversions"].to_numpy(dtype=float),
                )
            else:
                n_ctrl = None
                z_score = self.calculate_gsd_z_score_vectorized(
                    n_var=n_var,
                    x_var=frame["conversions"].to_numpy(dtype=float),
                    fixed_baseline_cr=baseline_cr,
                )
            cols = self._evaluate(
                n_var, n_ctrl, z_score, level, max_visitors, spending_method, alternative
            )
            rows = look_counts(frame)
            intervals = {
                row: _interval(rows, row, cols["z_bound"], baseline_cr, alternative)
                for row in set(cols["look"])
            }
            looks = [
                GroupSequentialLook(
                    **counts,
                    information_fraction=float(cols["information_fraction"][i]),
                    z_score=float(z_score[i]),
                    alpha_spent=float(cols["alpha_spent"][i]),
                    z_bound=float(cols["z_bound"][i]),
                    status=cols["status"][i],
                    **intervals[cols["look"][i]],
                )
                for i, counts in enumerate(rows)
            ]
            results.append(GroupSequentialTrajectory(
                variant_name=variant,
                control_name=control_group_name if two_sample else None,
                baseline_cr=None if two_sample else float(baseline_cr),
                looks=looks,
                risk_flags=_sparse_flags(looks[-1]),
                repeated_p_value=float(cols["repeated_p_value"]),
                analysis_settings=settings,
            ))
        return results

    def process_mean_trajectory(
        self,
        df: pd.DataFrame,
        alpha: float,
        max_units: int,
        spending_method: GSDSpendingMethod = GSDSpendingMethod.OBRIEN_FLEMING,
        control_group_name: str = "Control",
        alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
        look_id: Optional[str] = None,
    ) -> List[GroupSequentialMeanTrajectory]:
        """
        Group-sequential test of a mean or ratio metric from cumulative sums, one trajectory
        per challenger (roadmap B2, docs/dev/derivations/sequential-means.md, section 4).

        Expects the columns of ``SequentialEngine.process_mean_trajectory``: measurement_date,
        variant_name, ``units``, ``sum``, ``sum_sq`` and, for a ratio of totals,
        ``sum_denominator``, ``sum_denominator_sq`` and ``sum_cross``, or for a mean adjusted
        for a pre-period covariate ``sum_covariate``, ``sum_covariate_sq`` and
        ``sum_covariate_cross``, cumulative over each unit's total to date. Each challenger is compared with the control at the Sidak level
        1 - (1 - alpha)^(1/m) for m challengers.

        The statistic is z = observed_diff / sqrt(V), with Welch's variance (each ratio's
        delta-method variance for a ratio; for an adjusted mean Lin's estimate with the
        variance of the covariate mean, note section 5). Looks, information and spending time are those of
        ``process_test_trajectory`` with units in place of visitors: the information is
        n_var * n_ctrl / (n_var + n_ctrl), exact when each arm's spread and the split do not
        change, and t = min((units + control_units) / max_units, 1). With heavy tails that
        differ between the arms false positives exceed alpha, also with equal arms (up to 10.6%),
        and more with unequal arms (up to 26% at a nominal 5% with the heavier
        tail in the smaller arm at 200 visitors a day, note section 7.1).

        Returns:
            trajectories (list[GroupSequentialMeanTrajectory]): One per challenger, in order of
                first appearance, with one look per date (date order). Each look has the sums,
                the arms' estimates, observed_diff and its variance, information_fraction,
                z_score, alpha_spent, z_bound and status as in ``process_test_trajectory``, and
                the repeated interval at the look's boundary c: observed_diff +- c sqrt(V) for
                the difference and Fieller's interval at c for the relative lift (estimate /
                control_estimate - 1, with the arms' covariance for an adjusted mean), (-inf, inf) when open or unbounded. The difference's
                interval excludes 0 exactly when the look is significant. A look with fewer
                than 2 units or no denominator in an arm, or no variance in both, has z 0.

                repeated_p_value: at the stopping look, or else the last look evaluated.

                risk_flags: insufficient_variance when no look has a variance.

                analysis_settings: alpha, alpha_per_comparison (Sidak level), correction,
                alternative, max_visitors (max_units), spending_function, metric_kind and
                input_hash (challenger and look index with the sums, in date order).

        Raises:
            ValueError: If max_units <= 0, a column is missing, only some denominator or
                covariate columns are given or both sets are, units are not whole numbers or decrease between dates, or
                df has no challenger or no control rows.
        """
        return gsd_mean_trajectories(
            self, df, alpha, max_units, spending_method, control_group_name, alternative, look_id
        )


def _interval(rows, row: int, bounds, baseline_cr, alternative) -> dict:
    """The repeated interval of the look at ``row`` (-1: before any look, the whole range)."""
    c = rows[max(row, 0)]
    ends = repeated_interval(
        c["conversions"], c["visitors"], c.get("control_conversions"),
        c.get("control_visitors"), baseline_cr,
        float(bounds[row]) if row >= 0 else math.inf, AlternativeHypothesis(
            alternative).value,
    )
    keys = ("ci_diff_low", "ci_diff_high", "ci_relative_low", "ci_relative_high")
    return {k: float(v) for k, v in zip(keys, ends)}


def _sparse_flags(look: GroupSequentialLook) -> List[RiskFlag]:
    """sparse_conversions when an arm at this look has fewer than 5 conversions or 5
    non-conversions (the rule of foe.frequentist.flags)."""
    arms = [(look.conversions, look.visitors)]
    if look.control_visitors is not None:
        arms.append((look.control_conversions, look.control_visitors))
    if any(is_sparse(c, n) for c, n in arms):
        return [RiskFlag.SPARSE_CONVERSIONS]
    return []
