"""
Group-sequential design (GSD) for conversion experiments: Lan-DeMets error spending with
boundaries computed by recursive numerical integration (foe.stats.group_sequential). Derivation:
docs/dev/derivations/group-sequential-boundaries.md.
"""

import math
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

from foe.core.models import AlternativeHypothesis
from foe.sequential.engine import TestType
from foe.stats.group_sequential import (
    ErrorSpendingBoundary,
    obrien_fleming_spent,
    pocock_spent,
)

# A row is a new look only when the information has grown by at least this fraction since the
# last look (or when it is the final look). Smaller steps add almost no information and would
# need a very fine integration grid; such a row keeps the last look's boundary and status.
MIN_INFORMATION_GROWTH = 1e-3


class GSDSpendingMethod(str, Enum):
    POCOCK = "pocock"
    OBRIEN_FLEMING = "obrien_fleming"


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
        Vectorized standard Z-score calculation for GSD boundaries.
        Expects raw numpy arrays of cumulative counts.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            p_var = x_var / np.maximum(n_var, 1)

            if fixed_baseline_cr is not None:
                # ONE-SAMPLE LOGIC
                p_base = fixed_baseline_cr
                se = np.sqrt((p_base * (1 - p_base)) / np.maximum(n_var, 1))
                z_score = (p_var - p_base) / se
            else:
                # MULTI-SAMPLE LOGIC
                if n_ctrl is None or x_ctrl is None:
                    raise ValueError("Multi-sample test requires Control arrays.")

                p_ctrl = x_ctrl / np.maximum(n_ctrl, 1)
                p_pool = (x_var + x_ctrl) / np.maximum(n_var + n_ctrl, 1)

                se = np.sqrt(
                    p_pool * (1 - p_pool) * (1.0 / np.maximum(n_var, 1) + 1.0 / np.maximum(n_ctrl, 1))
                )
                z_score = (p_var - p_ctrl) / se

        return np.where(np.isnan(z_score) | np.isinf(z_score), 0.0, z_score)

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
        return {
            "info_fraction_t": t,
            "alpha_spent": spent_col,
            "marginal_z_bound": bound_col,
            "status": status_col,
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
    ) -> pd.DataFrame:
        """
        Group-sequential evaluation of cumulative counts, one row per variant and date.

        Expects columns ['measurement_date', 'variant_name', 'visitors', 'conversions'], with
        cumulative counts. Each challenger is compared with the control (or with
        ``baseline_cr`` in a one-sample test) at the Sidak level 1 - (1 - alpha)^(1/m) for m
        challengers.

        Looks and information. Every date is a look once its information has grown by at
        least 0.1% since the previous look: n_var * n_ctrl / (n_var + n_ctrl) for two samples,
        n_var for one sample. The spending time is t = min(visitors / max_visitors, 1), with
        both arms' visitors in the two-sample case. The first date with t = 1 is the final look
        and spends what is left. A row that is not a new look, and every row after the test has
        stopped, repeats the last look's boundary, alpha spent and status.

        Output columns added per row:
            info_fraction_t  -- spending time t
            z_score          -- pooled two-proportion z (variant minus control or baseline)
            alpha_spent      -- cumulative alpha spent by the last look (both sides together
                                for a two-sided test)
            marginal_z_bound -- the look's boundary c on the z scale: reject when |z| >= c
                                (two-sided), z >= c ("greater") or z <= -c ("less"); inf
                                before the first alpha is spent
            status           -- 'significant' (final once reached), 'cap_reached' (the
                                final look did not cross) or 'continue'

        An empty frame, max_visitors <= 0, or a two-sample frame without the control returns
        an empty DataFrame. Cumulative counts that decrease raise ValueError.
        """
        if df.empty or max_visitors <= 0:
            return pd.DataFrame()
        alternative = AlternativeHypothesis(alternative)

        df = df.groupby(["variant_name", "measurement_date"]).last().reset_index()
        df = df.sort_values("measurement_date")
        variants_to_test = [
            v for v in df["variant_name"].unique() if v != control_group_name
        ]
        m = len(variants_to_test)
        level = 1.0 - (1.0 - alpha) ** (1.0 / m) if m > 1 else alpha

        results = []
        if test_type == TestType.MULTI_SAMPLE:
            if control_group_name not in df["variant_name"].values:
                return pd.DataFrame()
            ctrl_df = df[df["variant_name"] == control_group_name].set_index("measurement_date")

            for variant in variants_to_test:
                var_df = df[df["variant_name"] == variant].set_index("measurement_date")
                merged = var_df.join(ctrl_df, how="outer", lsuffix="_var", rsuffix="_ctrl")
                merged = merged.sort_index().ffill().fillna(0).reset_index()
                merged["variant_name"] = variant

                merged["z_score"] = self.calculate_gsd_z_score_vectorized(
                    n_var=merged["visitors_var"].values,
                    x_var=merged["conversions_var"].values,
                    n_ctrl=merged["visitors_ctrl"].values,
                    x_ctrl=merged["conversions_ctrl"].values,
                )
                cols = self._evaluate(
                    merged["visitors_var"].values, merged["visitors_ctrl"].values,
                    merged["z_score"].values, level, max_visitors, spending_method,
                    alternative,
                )
                for name, values in cols.items():
                    merged[name] = values
                results.append(merged)

        elif test_type == TestType.ONE_SAMPLE:
            if baseline_cr is None:
                raise ValueError("baseline_cr must be provided for One-Sample tests.")

            for variant in variants_to_test:
                merged = df[df["variant_name"] == variant].copy().reset_index(drop=True)
                merged["z_score"] = self.calculate_gsd_z_score_vectorized(
                    n_var=merged["visitors"].values,
                    x_var=merged["conversions"].values,
                    fixed_baseline_cr=baseline_cr,
                )
                cols = self._evaluate(
                    merged["visitors"].values, None, merged["z_score"].values, level,
                    max_visitors, spending_method, alternative,
                )
                for name, values in cols.items():
                    merged[name] = values
                results.append(merged)

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()
