import itertools
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple

from foe.core.input_hash import coded, input_hash, numeric, text_labels
from foe.core.wording import fmt_p_value
from foe.core.models.flags import RiskFlag
from foe.core.models.rows import InteractionScreenTerm, InteractionTerm
from foe.core.models.settings import AnalysisSettings, Correction, echo
from foe.interaction.design import DesignColumn, factorial_design
from foe.stats.distributions import chi2, norm
from foe.stats.glm import BinomialGLMResult, binomial_glm
from foe.stats.multiple_testing import benjamini_hochberg

_SEPARATION_WARNING = (
    "Perfect separation detected — one or more variant combinations "
    "may have a 0% or 100% conversion rate. Affected coefficient "
    "estimates and p-values should be treated with caution."
)
_NOT_ESTIMABLE_CONCLUSION = (
    "Not estimable: the data lacks the variant combinations needed to "
    "separate this term from the others."
)


def _interaction_settings(
    df: pd.DataFrame, test_cols: List[str], alpha: float, correction: Correction
) -> AnalysisSettings:
    """
    analysis_settings of both interaction methods. input_hash covers each
    test column (as index in sorted label order, labels excluded),
    conversions and visitors, rows sorted.
    """
    columns = []
    for col in test_cols:
        labels = text_labels(df[col])
        columns.append(
            coded("test", labels, sorted({v for v in labels if v is not None}))
        )
    columns += [numeric("conversions", df["conversions"]),
                        numeric("visitors", df["visitors"])]
    return echo(
        input_hash(columns, sort_rows=True),
        alpha=float(alpha),
        alpha_per_comparison=float(alpha),
        correction=correction,
    )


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
        term_label: str,
        coef: float,
        p_value: float,
        alpha: float = 0.05,
        is_interaction: Optional[bool] = None,
        p_label: str = "p",
    ) -> str:
        """
        Statement for one term of the logistic model (logit link), so a
        coefficient is a difference in log-odds. A main effect is the variant's
        effect when the other tests show their control; an interaction is how
        far the combination departs from the two effects added on the log-odds
        scale. The text quotes the coefficient and p-value (``p_label`` "q" for
        the screening's Benjamini-Hochberg value) and names no action
        (docs/dev/design/calibrated-statements.md).

        Pass is_interaction; when it is None, it is inferred from the label
        ("Clash/Synergy" in term_label), which a variant name can fool.
        """
        is_significant = bool(p_value < alpha)
        if is_interaction is None:
            is_interaction = "Clash/Synergy" in term_label
        p_text = p_label + fmt_p_value(p_value)[1:]  # "p = 0.0123" -> "q = 0.0123"
        stats_ = f"coefficient {coef:+.3f} on the log-odds scale, {p_text}"

        if not is_interaction:
            if not is_significant:
                return (
                    f"Inconclusive: no statistically significant effect of this variant "
                    f"when the other tests show their control ({stats_}). That does not "
                    "show that it has no effect."
                )
            up = coef > 0
            return (
                f"Significant {'positive' if up else 'negative'} effect: this variant "
                f"{'raises' if up else 'lowers'} the conversion rate when the other tests "
                f"show their control ({stats_})."
            )

        if not is_significant:
            return (
                f"No significant interaction: the data do not show these variants "
                f"changing each other's effect ({stats_}). An interaction too small "
                "for this test to detect is not ruled out."
            )
        if coef > 0:
            return (
                f"Positive interaction: together these variants convert better than "
                f"their separate effects predict on the log-odds scale ({stats_})."
            )
        return (
            f"Negative interaction: together these variants convert worse than "
            f"their separate effects predict on the log-odds scale ({stats_})."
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
        """
        Prepares a copy of the input for model fitting: test columns cast to
        str and a non_conversions column added. Rows are not aggregated.
        """
        df = input_df.copy()
        for col in test_cols:
            df[col] = df[col].astype(str)
        df["non_conversions"] = df["visitors"] - df["conversions"]
        return df

    def run_interaction_analysis(
        self, df: pd.DataFrame, test_cols: List[str], alpha: float = 0.05
    ) -> Tuple[List[InteractionTerm], List[str]]:
        """
        Fits the full-factorial binomial GLM (logit link) on the variant
        combinations, summed over rows, and returns one row per model term.
        Each test's reference level is its alphabetically first variant.

        Returns:
            results (list[InteractionTerm]): One entry per model term, in
                the design's column order, with fields: term, raw_term
                (formula notation, e.g. C(t1)[T.B]:C(t2)[T.B]), is_interaction,
                coefficient, std_err, z_score, p_value, is_significant,
                conclusion. A term the data cannot estimate (its variant
                combinations are missing) has nan coefficient, std_err,
                z_score and p_value. analysis_settings: alpha, correction
                ("none") and input_hash (each test column as index in
                sorted label order, conversions, visitors, rows sorted).
                risk_flags: separation or
                not_converged (model-level, on every term) and
                term_not_estimable (that term only).
            fit_warnings (list[str]): Human-readable messages: perfect
                separation (a variant combination with a 0% or 100%
                conversion rate), terms that are not estimable, and
                non-convergence (reported only when there is no separation).
        """
        self._validate_inputs(df, test_cols)
        settings = _interaction_settings(df, test_cols, alpha, Correction.NONE)
        processed_df = self.prepare_aggregated_format(df, test_cols)
        cells = (
            processed_df.groupby(test_cols, sort=True)[["visitors", "conversions"]]
            .sum()
            .reset_index()
        )
        X, columns = factorial_design(cells, test_cols)

        try:
            fit = binomial_glm(X, cells["conversions"], cells["visitors"])
        except (ValueError, np.linalg.LinAlgError) as e:
            raise ValueError(f"Interaction model fitting failed: {e}") from e

        fit_warnings: List[str] = []
        model_flags: List[RiskFlag] = []
        # The factorial model is saturated on the observed combinations, so
        # its MLE exists exactly when no combination has a 0% or 100% rate.
        conv, vis = cells["conversions"], cells["visitors"]
        if ((conv == 0) | (conv == vis)).any() or fit.boundary:
            fit_warnings.append(_SEPARATION_WARNING)
            model_flags.append(RiskFlag.SEPARATION)
        elif not fit.converged:
            model_flags.append(RiskFlag.NOT_CONVERGED)
            fit_warnings.append(
                f"The model did not converge in {fit.iterations} iterations. "
                f"Coefficient estimates and p-values may be unreliable."
            )
        if fit.aliased.any():
            terms = [c.term for c, a in zip(columns, fit.aliased) if a]
            fit_warnings.append(
                f"Not estimable: {', '.join(terms)}. Some variant combinations have "
                f"no data, so these terms cannot be separated from the others and "
                f"were left out of the model."
            )

        results = self._format_results(columns, fit, alpha, model_flags)
        return [
            InteractionTerm(**row, analysis_settings=settings) for row in results
        ], fit_warnings

    def _format_results(
        self,
        columns: List[DesignColumn],
        fit: BinomialGLMResult,
        alpha: float,
        model_flags: List[RiskFlag],
    ) -> List[Dict[str, Any]]:
        """
        One JSON-ready dict per design column. Uses the caller-supplied alpha
        for both is_significant and conclusion so the two always agree.
        model_flags (separation, non-convergence) go on every term;
        term_not_estimable only on aliased terms.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            z_scores = fit.params / fit.bse
        p_values = 2.0 * norm.sf(np.abs(z_scores))

        results = []
        for col, coef, se, z, p, aliased in zip(
            columns, fit.params, fit.bse, z_scores, p_values, fit.aliased
        ):
            if aliased:
                conclusion = _NOT_ESTIMABLE_CONCLUSION
            elif col.is_intercept:
                # The intercept is the raw control state, not an effect.
                conclusion = "Baseline Group"
            else:
                conclusion = self.generate_interaction_conclusion(
                    term_label=col.term,
                    coef=float(coef),
                    p_value=float(p),
                    alpha=alpha,
                    is_interaction=col.is_interaction,
                )
            results.append(
                {
                    "term": col.term,
                    "raw_term": col.raw_term,
                    "is_interaction": col.is_interaction,
                    "coefficient": float(coef),
                    "std_err": float(se),
                    "z_score": float(z),
                    "p_value": float(p),
                    "is_significant": bool(p < alpha),
                    "conclusion": conclusion,
                    "risk_flags": (
                        [*model_flags, RiskFlag.TERM_NOT_ESTIMABLE]
                        if aliased else list(model_flags)
                    ),
                }
            )
        return results

    # --- Pairwise interaction screen ---------------------------------------

    def screen_pairwise_interactions(
        self, df: pd.DataFrame, test_cols: List[str], alpha: float = 0.05
    ) -> Tuple[List[InteractionScreenTerm], List[str]]:
        r"""
        Screens every pair of concurrent tests for an interaction, the way
        large experimentation platforms monitor overlapping experiments.
        Unlike run_interaction_analysis, this has no limit on the number of
        tests.

        For each pair (A, B), the data is summed over all other tests and
        the \(A \times B\) interaction of a saturated logistic model is
        computed in closed form: for variants \(a\) and \(b\) against the
        reference levels,
        \(\log \mathrm{OR}(a \mid B = b) - \log \mathrm{OR}(a \mid B = \mathrm{ref})\).
        With two tests this equals the
        interaction term of run_interaction_analysis exactly (coefficient,
        standard error, z and p), unless a continuity correction was applied.
        With three or more tests, each pairwise effect is estimated on the
        data pooled over the other tests' variants, and three-way and higher
        interactions are not estimated.

        Reference levels follow run_interaction_analysis: the alphabetically
        first variant of each test.

        Significance is decided on Benjamini-Hochberg adjusted p-values
        (`q_value`) across all interaction terms of all pairs, so the false
        discovery rate is controlled at `alpha` however many tests are
        screened. `is_significant` and `conclusion` use `q_value`.

        Returns:
            results (list[InteractionScreenTerm]): One entry per interaction
                term, in pair order (test_cols order) and, within a pair,
                the design's column order. Each entry has the keys of run_interaction_analysis
                (term, raw_term, coefficient, std_err, z_score, p_value,
                is_significant, conclusion; raw_term in formula notation, so
                `":" in raw_term` holds), plus:

                - q_value: Benjamini-Hochberg adjusted p-value.
                - risk_flags: ["continuity_correction_applied"] when the
                  pair needed the 0.5 correction, otherwise empty.
                - is_interaction: always True.
                - analysis_settings: alpha, correction
                  ("benjamini_hochberg") and input_hash; the same on every
                  row.
                - test_pair: [A, B].
                - pair_chi2, pair_df, pair_p_value: joint Wald test that all
                  \(A \times B\) interaction terms are zero (one per pair,
                  repeated on each of its rows). Equals the term's \(z^2\)
                  for two-arm tests.
            warnings (list[str]): Pairs that were skipped (a variant
                combination with no visitors, or a test with a single
                variant) and pairs where a 0% or 100% conversion cell
                required a continuity correction.
        """
        if len(test_cols) < 2:
            raise ValueError("A pairwise screen needs at least two test columns.")
        if len(set(test_cols)) != len(test_cols):
            raise ValueError("test_cols contains duplicate column names.")
        self._validate_data(df, test_cols)
        settings = _interaction_settings(
            df, test_cols, alpha, Correction.BENJAMINI_HOCHBERG
        )

        processed_df = self.prepare_aggregated_format(df, test_cols)

        rows: List[Dict[str, Any]] = []
        screen_warnings: List[str] = []
        for test_a, test_b in itertools.combinations(test_cols, 2):
            pair_rows, pair_warning = self._screen_pair(processed_df, test_a, test_b)
            rows.extend(pair_rows)
            if pair_warning:
                screen_warnings.append(pair_warning)

        q_values = benjamini_hochberg([r["p_value"] for r in rows])
        results = []
        for row, q in zip(rows, q_values):
            q = float(q)
            conclusion = self.generate_interaction_conclusion(
                term_label=row["term"],
                coef=row["coefficient"],
                p_value=q,
                p_label="q",
                alpha=alpha,
                is_interaction=True,
            )
            results.append(InteractionScreenTerm(
                **row,
                q_value=q,
                is_significant=bool(q < alpha),
                conclusion=conclusion,
                analysis_settings=settings,
            ))
        return results, screen_warnings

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
        pair_flags: List[RiskFlag] = []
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
            pair_flags = [RiskFlag.CONTINUITY_CORRECTION_APPLIED]

        non_conversions = visitors - conversions
        log_odds = np.log(conversions / non_conversions)
        cell_var = 1.0 / conversions + 1.0 / non_conversions

        # Contrast per interaction term, in the design's column order (the first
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
                    "risk_flags": list(pair_flags),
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
