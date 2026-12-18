import datetime
import string
import numpy as np
import pandas as pd
from foe.stats.distributions import norm, beta
from typing import List, Dict, Tuple, Any, Optional
from foe.core.models import (
    AlternativeHypothesis,
    InteractionTerm,
    SequentialTrajectory,
    SingleTargetForecast,
)


class VizEngine:
    """
    Translates statistical data into JSON-ready coordinate structures
    for UI charting libraries (Altair, Plotly, Vega-Lite).
    """

    # --- Data Quality visualizations ---

    @staticmethod
    def get_srm_viz_data(
        visitor_counts: List[int], expected_counts: List[float]
    ) -> Dict[str, Any]:
        """Prepares data in a 'melted' format ready for grouped bar charts."""
        alphabet = string.ascii_uppercase
        num_variants = len(visitor_counts)
        melted_data = []

        for i in range(num_variants):
            variant_label = alphabet[i]
            melted_data.append(
                {
                    "Variant": variant_label,
                    "Metric": "Observed",
                    "Count": visitor_counts[i],
                    "opacity": 1.0
                }
            )
            melted_data.append(
                {
                    "Variant": variant_label,
                    "Metric": "Expected",
                    "Count": round(expected_counts[i]),
                    "opacity": 0.4
                }
            )

        return {
            "chart_data": melted_data,
            "chart_caption": "Comparison of observed traffic vs. expected allocation. Large visual discrepancies indicate an SRM."
        }

    # --- Frequentist visualizations ---

    @staticmethod
    def get_z_distribution_coords(
        mean: float, std_error: float, n_points: int = 100
    ) -> Dict[str, Any]:
        """Generates X and Y coordinates for a Normal Distribution curve.
        A standard error that is not a positive finite number, or a mean that
        is not finite, gives empty coordinates."""
        if not (np.isfinite(std_error) and std_error > 0 and np.isfinite(mean)):
            return {
                "x": [],
                "y": [],
                "chart_caption": "Invalid data: the standard error must be positive and finite."
            }

        x = np.linspace(mean - 4 * std_error, mean + 4 * std_error, n_points)
        y = norm.pdf(x, mean, std_error)

        return {
            "x": x.tolist(),
            "y": y.tolist(),
            "chart_caption": f"Normal distribution centered at {mean:.4f} with a standard error of {std_error:.4f}."
        }

    @staticmethod
    def get_power_curve_coords(
        control_cr: float,
        sample_size: int,
        alpha: float,
        alternative: AlternativeHypothesis,
        mde_range: Tuple[float, float] = (0.01, 0.2),
        n_points: int = 20
    ) -> Dict[str, Any]:
        """Calculates Power (Y) for various Minimum Detectable Effects (X).
        A control rate outside (0, 1) or a sample size below 1 gives empty
        coordinates."""
        if not (0 < control_cr < 1 and sample_size >= 1):
            return {"mde": [], "power": [], "chart_caption": (
                "Invalid data: the control rate must lie strictly between 0 and 1."
            )}
        mde_steps = np.linspace(mde_range[0], mde_range[1], n_points)
        powers = []

        var_base = control_cr * (1 - control_cr)
        se_diff = np.sqrt((var_base / sample_size) + (var_base / sample_size))
        z_alpha = norm.ppf(
            1 - alpha / (2 if alternative == AlternativeHypothesis.TWO_SIDED else 1)
        )

        target_mde_80 = None
        for mde in mde_steps:
            z_delta = (mde * control_cr) / se_diff
            power = float(norm.cdf(z_delta - z_alpha))
            powers.append(power)
            if target_mde_80 is None and power >= 0.80:
                target_mde_80 = mde

        caption = "Power Curve showing test sensitivity."
        if target_mde_80:
            caption = f"At this sample size, the test achieves standard 80% power for an MDE of ~{target_mde_80:.2%}."

        return {"mde": mde_steps.tolist(), "power": powers, "chart_caption": caption}

    @staticmethod
    def get_frequentist_forest_plot(
        variant_labels: List[str],
        uplifts: List[float],
        conf_intervals: List[Optional[Tuple[float, float]]],
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Formats relative lifts and their intervals for whisker charts.

        conf_intervals must be on the same scale as uplifts: pass each
        result's ci_relative (FrequentistResult or BoschlooResult). Do not
        pass ci_diff, which is on the absolute scale, or ci_diff divided by
        the control rate, which ignores the control rate's own uncertainty
        and undercovers for positive lifts.

        An interval of None (no relative interval available) gives None
        error bars and is_significant False; an uplift of None (a control
        without conversions) gives None for the point and the error bars.
        alpha is the level the intervals were computed at; it sets the
        caption's confidence level.
        """
        forest_data = []
        sig_count = 0
        for label, uplift, interval in zip(variant_labels, uplifts, conf_intervals):
            if interval is None or uplift is None:
                forest_data.append(
                    {
                        "label": label,
                        "mean": None if uplift is None else float(uplift),
                        "error_minus": None,
                        "error_plus": None,
                        "is_significant": False,
                    }
                )
                continue
            low, high = interval
            is_sig = not (low <= 0 <= high)
            if is_sig:
                sig_count += 1
            forest_data.append(
                {
                    "label": label,
                    "mean": float(uplift),
                    "error_minus": float(uplift - low),
                    "error_plus": float(high - uplift),
                    "is_significant": is_sig
                }
            )

        level = f"{(1 - alpha) * 100:g}%"
        return {
            "chart_data": forest_data,
            "chart_caption": f"Effect sizes and {level} Confidence Intervals. {sig_count} variant(s) show a statistically significant effect."
        }

    # --- Bayesian Visualizations ---

    @staticmethod
    def get_bayesian_density_coords(
        alpha: float, beta_param: float, n_points: int = 100
    ) -> Dict[str, Any]:
        """Generates X (CR) and Y (Density) for the Beta distribution curve."""
        x_min, x_max = beta.ppf([0.001, 0.999], alpha, beta_param)
        x = np.linspace(x_min, x_max, n_points)
        y = beta.pdf(x, alpha, beta_param)
        return {"x": x.tolist(), "y": y.tolist()}

    @staticmethod
    def get_bayesian_winner_status(
        prob_variant_best: float, prob_control_best: float, threshold: float
    ) -> Dict[str, str]:
        """Translates probabilities into semantic labels for UI rendering."""
        p_best_pct = prob_variant_best * 100
        p_ctrl_pct = prob_control_best * 100

        if p_best_pct >= threshold:
            return {
                "label": "winner",
                "color": "green",
                "class": "success",
                "summary": f"Clear Winner: Variant has a {p_best_pct:.1f}% chance of being best."
            }
        elif p_ctrl_pct >= threshold:
            return {
                "label": "loss averted",
                "color": "red",
                "class": "danger",
                "summary": f"Loss Averted: Control has a {p_ctrl_pct:.1f}% chance of being best."
            }
        else:
            return {
                "label": "inconclusive",
                "color": "black",
                "class": "neutral",
                "summary": "Inconclusive: Neither variant meets the probability threshold to declare a winner."
            }

    # --- Sequential ---

    @staticmethod
    def get_sequential_chart_data(
        trajectories: List[SequentialTrajectory],
    ) -> Dict[str, Any]:
        """
        Maps the trajectories of SequentialEngine.process_test_trajectory to
        UI coordinates: per challenger, date (dates as YYYY-MM-DD), llr,
        status and visitors of each look.
        """
        if not trajectories:
            return {
                "trajectories": [],
                "upper_bound": 0.0,
                "lower_bound": 0.0,
                "chart_caption": "No sequential data available."
            }

        # The boundaries and max_visitors are constant per call.
        first = trajectories[0]
        upper = float(first.looks[0].upper_bound)
        lower = float(first.looks[0].lower_bound)
        max_visitors_out = first.analysis_settings.max_visitors

        def _date(value: Any) -> Any:
            if isinstance(value, (datetime.date, datetime.datetime)):
                return value.strftime("%Y-%m-%d")
            return value

        out = []
        for trajectory in trajectories:
            out.append({
                "variant": trajectory.variant_name,
                "data": [
                    {
                        "date": _date(look.measurement_date),
                        "llr": look.llr,
                        "status": look.status.value,
                        "visitors": look.visitors,
                    }
                    for look in trajectory.looks
                ],
            })

        return {
            "max_visitors": max_visitors_out,
            "upper_bound": upper,
            "lower_bound": lower,
            "trajectories": out,
            "chart_caption": "Sequential Log-Likelihood Ratio (LLR) trajectory over time. Test stops when a trajectory crosses the upper or lower boundary."
        }

    # --- Interaction Analysis ---

    @staticmethod
    def get_interaction_forest_plot(
        results: List[InteractionTerm], alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Formats InteractionEngine.run_interaction_analysis results for a
        forest plot: one point per model term with its Wald confidence
        interval, coefficient ± z * std_err at the 1 - alpha level.

        Args:
            results: The per-term list returned by run_interaction_analysis.
                The intercept and terms the data cannot estimate (nan
                coefficient) are left out.
            alpha: Significance level for the intervals; pass the alpha used
                for the analysis so the plot agrees with its is_significant.
        """
        z = float(norm.ppf(1 - alpha / 2))

        forest_data = []
        interaction_count = 0

        for row in results:
            coef, se = row.coefficient, row.std_err
            if row.raw_term == "Intercept" or not (
                np.isfinite(coef) and np.isfinite(se)
            ):
                continue
            low, high = coef - z * se, coef + z * se
            is_significant = not (low <= 0 <= high)
            if is_significant and row.is_interaction:
                interaction_count += 1

            forest_data.append(
                {
                    "label": row.term,
                    "raw_label": row.raw_term,
                    "mean_effect": float(coef),
                    "error_minus": float(coef - low),
                    "error_plus": float(high - coef),
                    "is_significant": is_significant,
                    "color_state": "significant" if is_significant else "neutral"
                }
            )

        caption = "Interaction Forest Plot."
        if interaction_count > 0:
            caption += f" Detected {interaction_count} statistically significant interaction(s) (synergies/clashes)."

        # Return sorted data (smallest effect size first for y-axis order)
        return {
            "chart_data": sorted(forest_data, key=lambda x: x["mean_effect"]),
            "chart_caption": caption,
        }

    @staticmethod
    def get_interaction_point_coords(
        df: pd.DataFrame, kpi: str, segment_column: str
    ) -> Dict[str, Any]:
        """Calculates the mean KPI for every 'Variant X Segment' pair."""
        means = (
            df.groupby(["experience_variant_label", segment_column], observed=True)[kpi]
            .mean()
            .reset_index()
        )

        # Ensure floats for JSON serialization
        means[kpi] = means[kpi].astype(float)

        return {
            "chart_data": means.to_dict(orient="records"),
            "chart_caption": f"Average {kpi} broken down by Variant and {segment_column}."
        }

    # --- Forecasting ---

    @staticmethod
    def get_forecasting_chart_data(
        history: pd.DataFrame, result: SingleTargetForecast, target: str
    ) -> Dict[str, Any]:
        """
        Formats a SingleTargetForecast (foe.core.models, from
        ForecastingEngine.fit()) for a historical-vs-forecast chart: actual
        history, the yhat central line, and the uncertainty band as a
        separate series so it isn't mistaken for a second forecast line.

        Args:
            history: Resampled history with a `ds` column and a `y` column
                (the raw target values ForecastingEngine fit on).
            result:  A SingleTargetForecast.
            target:  Label used in `chart_caption` (e.g. "conversions").
        """
        hist = history[["ds", "y"]].copy()
        hist["ds"] = pd.to_datetime(hist["ds"]).dt.strftime("%Y-%m-%d")

        forecast_records = [
            {"ds": p.ds.isoformat(), "yhat": p.yhat} for p in result.forecast
        ]
        expected_range = [
            {"ds": p.ds.isoformat(), "yhat_lower": p.yhat_lower, "yhat_upper": p.yhat_upper}
            for p in result.forecast
        ]

        return {
            "history": hist.to_dict(orient="records"),
            "forecast": forecast_records,
            "expected_range": expected_range,
            "chart_caption": (
                f"Forecast for {target}: the line is the central forecast, "
                "the shaded band is the expected range."
            ),
        }
