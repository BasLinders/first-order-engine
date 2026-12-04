import itertools
import re
import warnings as _warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import patsy
from typing import Any, Dict, List, Tuple

from foe.stats.distributions import chi2, norm
from foe.stats.multiple_testing import benjamini_hochberg

# Pre-compiled regex for parsing statsmodels coefficient names like:
# "C(test1)[T.VariantB]"  →  group(1)="test1", group(2)="VariantB"
_COEF_TERM_RE = re.compile(r"C\((\w+)\)\[T\.([^\]]+)\]")


class InteractionEngine:
    """
    Analyzes synergies and clashes between concurrent A/B tests.
    Strictly returns JSON-serializable primitives for Cloud APIs.
    """

    # A full factorial model produces 2^N terms; beyond 4 tests the model
    # becomes numerically unstable and very hard to interpret.
    MAX_TESTS = 4

    @staticmethod
    def generate_interaction_conclusion(
        term_label: str, coef: float, p_value: float, alpha: float = 0.05
    ) -> str:
        """
        Generates definitive business statements for main effects and interactions.
        """
        is_significant = bool(p_value < alpha)
        is_interaction = "Clash/Synergy" in term_label

        if not is_interaction:
            if not is_significant:
                return "Flat: This variant does not have a statistically significant independent effect."
            direction = "Positive" if coef > 0 else "Negative"
            return f"Significant {direction} Independent Effect: This variant significantly alters conversion rates on its own."

        # Interaction Logic
        if not is_significant:
            return "Independent: These variants do not significantly interfere with each other. It is safe to run them concurrently."

        if coef > 0:
            return (
                "Synergy Detected: Combining these variants yields a higher conversion rate "
                "than the sum of their individual effects. Highly recommended to deploy together."
            )
        else:
            return (
                "Clash/Cannibalization: Combining these variants hurts overall performance, "
                "yielding worse results than expected. Do not deploy these variants to the same users."
            )

    @staticmethod
    def check_data_quality(df: pd.DataFrame, test_cols: List[str]) -> List[str]:
        """
        Returns soft warnings (not errors) about data conditions likely to
        cause perfect separation in the GLM. Intended to be surfaced to the
        caller before fitting so the root cause of any separation warnings
        is clear.
        """
        messages: List[str] = []

        def _combo_label(row: pd.Series) -> str:
            return " / ".join(f"{col}={row[col]}" for col in test_cols)

        zero_rate_rows = df[df["conversions"] == 0]
        full_rate_rows = df[df["conversions"] == df["visitors"]]

        if not zero_rate_rows.empty:
            combos = zero_rate_rows.apply(_combo_label, axis=1).tolist()
            messages.append(
                f"The following segment(s) have a 0% conversion rate, which can cause "
                f"perfect separation — coefficient estimates may be unreliable: "
                f"{', '.join(combos)}."
            )
        if not full_rate_rows.empty:
            combos = full_rate_rows.apply(_combo_label, axis=1).tolist()
            messages.append(
                f"The following segment(s) have a 100% conversion rate, which can cause "
                f"perfect separation — coefficient estimates may be unreliable: "
                f"{', '.join(combos)}."
            )

        return messages

    @staticmethod
    def prepare_aggregated_format(
        input_df: pd.DataFrame, test_cols: List[str]
    ) -> pd.DataFrame:
        """Prepares a cleaned, aggregated dataframe for model fitting."""
        df = input_df.copy()
        for col in test_cols:
            df[col] = df[col].astype(str)
        df["non_conversions"] = df["visitors"] - df["conversions"]
        return df

    def run_interaction_analysis(
        self, df: pd.DataFrame, test_cols: List[str], alpha: float = 0.05
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Orchestrates preparation, model fitting, and JSON-safe extraction.
        Builds the design matrix safely using patsy to avoid formula parser bugs.

        Returns
        -------
        results : list[dict]
            One entry per model term, with JSON-serializable fields.
        fit_warnings : list[str]
            Human-readable messages for any PerfectSeparationWarning or
            numerical RuntimeWarning raised during fitting.
        """
        from statsmodels.genmod.generalized_linear_model import PerfectSeparationWarning

        self._validate_inputs(df, test_cols)
        processed_df = self.prepare_aggregated_format(df, test_cols)

        # 1. Prepare 2D Endogenous Variable (Response)
        endog = processed_df[["conversions", "non_conversions"]].to_numpy()

        # 2. Build Exogenous Design Matrix via patsy
        formula_rhs = " * ".join([f"C({col})" for col in test_cols])
        exog = patsy.dmatrix(
            f"~ {formula_rhs}", data=processed_df, return_type="dataframe"
        )

        try:
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter("always")
                model = sm.GLM(
                    endog=endog,
                    exog=exog,
                    family=sm.families.Binomial(),
                ).fit()
        except Exception as e:
            raise ValueError(f"Interaction model fitting failed: {e}") from e

        # Translate captured warnings into readable strings and deduplicate.
        # statsmodels tends to emit each warning twice (once per IRLS pass).
        seen: set = set()
        fit_warnings: List[str] = []
        for w in caught:
            if issubclass(w.category, PerfectSeparationWarning):
                msg = (
                    "Perfect separation detected — one or more variant combinations "
                    "may have a 0% or 100% conversion rate. Affected coefficient "
                    "estimates and p-values should be treated with caution."
                )
            elif issubclass(w.category, RuntimeWarning) and "divide by zero" in str(w.message):
                msg = (
                    "Numerical instability during fitting (divide by zero in scale "
                    "calculation). This is typically a secondary symptom of perfect "
                    "separation — see the data quality warning above."
                )
            else:
                continue
            if msg not in seen:
                seen.add(msg)
                fit_warnings.append(msg)

        # 3. Extract and parse results into JSON format
        return self._format_summary_table(model, alpha=alpha), fit_warnings

    def _format_summary_table(
        self, model, alpha: float
    ) -> List[Dict[str, Any]]:
        """
        Parses the raw statsmodels summary into a JSON-ready list of dicts.
        Uses the caller-supplied alpha for both is_significant and conclusion
        so the two fields are always consistent.
        """
        summary_df = model.summary2().tables[1].copy()
        results = []

        for raw_name, row in summary_df.iterrows():
            clean_name = self._rename_coefficient(str(raw_name))
            coef = float(row["Coef."])
            p_val = float(row["P>|z|"])
            is_significant = bool(p_val < alpha)

            # Skip the intercept/baseline conclusion as it represents the raw control state
            conclusion = (
                "Baseline Group"
                if clean_name == "Baseline (Control Group)"
                else self.generate_interaction_conclusion(
                    term_label=clean_name, coef=coef, p_value=p_val, alpha=alpha
                )
            )

            results.append(
                {
                    "term": clean_name,
                    "raw_term": str(raw_name),
                    "coefficient": coef,
                    "std_err": float(row["Std.Err."]),
                    "z_score": float(row["z"]),
                    "p_value": p_val,
                    "is_significant": is_significant,
                    "conclusion": conclusion,
                }
            )

        return results

    # --- Pairwise interaction screen ---------------------------------------

    def screen_pairwise_interactions(
        self, df: pd.DataFrame, test_cols: List[str], alpha: float = 0.05
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Screens every pair of concurrent tests for an interaction, the way
        large experimentation platforms monitor overlapping experiments.
        Unlike run_interaction_analysis, this has no limit on the number of
        tests.

        For each pair (A, B), the data is summed over all other tests and
        the A x B interaction of a saturated logistic model is computed in
        closed form: for variants a and b against the reference levels,
        log OR(a | B=b) - log OR(a | B=ref). With two tests this equals the
        interaction term of run_interaction_analysis exactly (coefficient,
        standard error, z and p). With three or more tests, each pairwise
        effect is averaged over the other tests' variants, and three-way
        and higher interactions are not estimated.

        Reference levels follow run_interaction_analysis: the alphabetically
        first variant of each test.

        Significance is decided on Benjamini-Hochberg adjusted p-values
        (`q_value`) across all interaction terms of all pairs, so the false
        discovery rate is controlled at `alpha` however many tests are
        screened. `is_significant` and `conclusion` use `q_value`.

        Returns
        -------
        results : list[dict]
            One entry per interaction term, in pair order (test_cols order)
            and, within a pair, patsy's column order. Each entry has the
            keys of run_interaction_analysis (term, raw_term, coefficient,
            std_err, z_score, p_value, is_significant, conclusion; raw_term
            in patsy format, so `":" in raw_term` holds), plus:
            - q_value: Benjamini-Hochberg adjusted p-value.
            - is_interaction: always True.
            - test_pair: [A, B].
            - pair_chi2, pair_df, pair_p_value: joint Wald test that all
              A x B interaction terms are zero (one per pair, repeated on
              each of its rows). Equals the term's z^2 for two-arm tests.
        warnings : list[str]
            Pairs that were skipped (a variant combination with no
            visitors, or a test with a single variant) and pairs where a 0%
            or 100% conversion cell required a continuity correction.
        """
        if len(test_cols) < 2:
            raise ValueError("A pairwise screen needs at least two test columns.")
        if len(set(test_cols)) != len(test_cols):
            raise ValueError("test_cols contains duplicate column names.")
        self._validate_data(df, test_cols)

        processed_df = self.prepare_aggregated_format(df, test_cols)

        rows: List[Dict[str, Any]] = []
        screen_warnings: List[str] = []
        for test_a, test_b in itertools.combinations(test_cols, 2):
            pair_rows, pair_warning = self._screen_pair(processed_df, test_a, test_b)
            rows.extend(pair_rows)
            if pair_warning:
                screen_warnings.append(pair_warning)

        q_values = benjamini_hochberg([r["p_value"] for r in rows])
        for row, q in zip(rows, q_values):
            q = float(q)
            row["q_value"] = q
            row["is_significant"] = bool(q < alpha)
            row["conclusion"] = self.generate_interaction_conclusion(
                term_label=row["term"], coef=row["coefficient"], p_value=q, alpha=alpha
            )

        return rows, screen_warnings

    @staticmethod
    def _screen_pair(
        df: pd.DataFrame, test_a: str, test_b: str
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Interaction terms and joint Wald test for one pair of tests, on data
        summed over all other tests. Returns ([], warning) when the pair
        cannot be estimated.
        """
        levels_a = sorted(df[test_a].unique())
        levels_b = sorted(df[test_b].unique())
        pair_label = f"{test_a} x {test_b}"

        if len(levels_a) < 2 or len(levels_b) < 2:
            return [], (
                f"Skipped {pair_label}: each test needs at least two variants "
                f"to estimate an interaction."
            )

        grid = pd.MultiIndex.from_product([levels_a, levels_b], names=[test_a, test_b])
        cells = (
            df.groupby([test_a, test_b])[["visitors", "conversions"]]
            .sum()
            .reindex(grid, fill_value=0)
        )
        visitors = cells["visitors"].to_numpy(dtype=float)
        conversions = cells["conversions"].to_numpy(dtype=float)

        if (visitors == 0).any():
            empty = [f"{a} / {b}" for (a, b), n in zip(grid, visitors) if n == 0]
            return [], (
                f"Skipped {pair_label}: no visitors in variant combination(s) "
                f"{', '.join(empty)}. Every combination is needed to estimate "
                f"the interaction."
            )

        warning = ""
        if ((conversions == 0) | (conversions == visitors)).any():
            # Haldane-Anscombe correction: the log-odds of a 0% or 100% cell
            # is infinite, so add half a conversion and half a non-conversion
            # to every cell of the pair.
            conversions = conversions + 0.5
            visitors = visitors + 1.0
            warning = (
                f"{pair_label}: a variant combination has a 0% or 100% conversion "
                f"rate, so 0.5 was added to the conversions and non-conversions of "
                f"every combination for this pair. Treat its estimates with caution."
            )

        non_conversions = visitors - conversions
        log_odds = np.log(conversions / non_conversions)
        cell_var = 1.0 / conversions + 1.0 / non_conversions

        # Contrast per interaction term, in patsy's column order (the first
        # test's variant varies fastest). Cells are indexed i * len(levels_b) + j.
        n_b = len(levels_b)
        terms = [(i, j) for j in range(1, n_b) for i in range(1, len(levels_a))]
        contrasts = np.zeros((len(terms), len(levels_a) * n_b))
        for row, (i, j) in enumerate(terms):
            contrasts[row, i * n_b + j] += 1.0
            contrasts[row, i * n_b] -= 1.0
            contrasts[row, j] -= 1.0
            contrasts[row, 0] += 1.0

        coef = contrasts @ log_odds
        cov = (contrasts * cell_var) @ contrasts.T
        std_err = np.sqrt(np.diag(cov))
        z_score = coef / std_err
        p_value = 2.0 * norm.sf(np.abs(z_score))

        pair_chi2 = float(coef @ np.linalg.solve(cov, coef))
        pair_df = len(terms)
        pair_p = float(chi2.sf(pair_chi2, pair_df))

        rows = []
        for k, (i, j) in enumerate(terms):
            va, vb = levels_a[i], levels_b[j]
            rows.append(
                {
                    "term": f"{test_a} ({va}) & {test_b} ({vb}) — Clash/Synergy",
                    "raw_term": f"C({test_a})[T.{va}]:C({test_b})[T.{vb}]",
                    "coefficient": float(coef[k]),
                    "std_err": float(std_err[k]),
                    "z_score": float(z_score[k]),
                    "p_value": float(p_value[k]),
                    "is_interaction": True,
                    "test_pair": [test_a, test_b],
                    "pair_chi2": pair_chi2,
                    "pair_df": pair_df,
                    "pair_p_value": pair_p,
                }
            )
        return rows, warning

    # --- Validation -----------------------------------------------------------

    def _validate_inputs(self, df: pd.DataFrame, test_cols: List[str]) -> None:
        """Raises ValueError for any input that would cause a bad model fit."""
        if not test_cols:
            raise ValueError("test_cols must contain at least one column name.")

        if len(test_cols) > self.MAX_TESTS:
            raise ValueError(
                f"Cannot fit a factorial model with {len(test_cols)} tests "
                f"(maximum is {self.MAX_TESTS}). The model would produce "
                f"{2 ** len(test_cols)} terms and become numerically unstable."
            )

        self._validate_data(df, test_cols)

    @staticmethod
    def _validate_data(df: pd.DataFrame, test_cols: List[str]) -> None:
        """Column and count checks shared by the factorial model and the screen."""
        missing_cols = [
            c for c in [*test_cols, "visitors", "conversions"] if c not in df.columns
        ]
        if missing_cols:
            raise ValueError(f"Required columns missing from dataframe: {missing_cols}")

        if df["conversions"].lt(0).any():
            raise ValueError("'conversions' column contains negative values.")

        if df["visitors"].le(0).any():
            raise ValueError("'visitors' column contains zero or negative values.")

        if (df["conversions"] > df["visitors"]).any():
            raise ValueError(
                "Some rows have more conversions than visitors. Check your input data."
            )

        if df[test_cols].isnull().any().any():
            raise ValueError("Test variant columns contain null values.")

    @staticmethod
    def _rename_coefficient(name: str) -> str:
        """Converts a single statsmodels coefficient name to a readable label."""
        if name == "Intercept":
            return "Baseline (Control Group)"

        if ":" in name:
            parts = name.split(":")
            clean_parts = []
            for part in parts:
                m = _COEF_TERM_RE.fullmatch(part.strip())
                clean_parts.append(
                    f"{m.group(1)} ({m.group(2)})" if m else part.strip()
                )
            return " & ".join(clean_parts) + " — Clash/Synergy"

        m = _COEF_TERM_RE.fullmatch(name.strip())
        if m:
            return f"{m.group(1)} ({m.group(2)})"

        return name
