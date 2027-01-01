"""
InteractionEngine.screen_pairwise_interactions and foe.stats.multiple_testing
against reference values from R (glm binomial on the pair table summed over
the other tests, Wald chi-square from vcov, p.adjust(method = "BH")), R 4.6.2.

The glm fits use control = glm.control(epsilon = 1e-15, maxit = 100). At R's
default epsilon = 1e-8, IRLS stops early enough that its standard errors differ
from the exact closed form (evaluated at the MLE) around the 7th digit.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from foe.interaction import InteractionEngine
from foe.schemas import to_json
from foe.stats.multiple_testing import benjamini_hochberg

TOL = dict(rel=1e-10, abs=1e-12)


@pytest.fixture
def engine() -> InteractionEngine:
    return InteractionEngine()


def three_test_df() -> pd.DataFrame:
    # Same rows, in the same order, as expand.grid(t1, t2, t3) in R.
    combos = [(t1, t2, t3) for t3 in "ABC" for t2 in "AB" for t1 in "AB"]
    df = pd.DataFrame(combos, columns=["t1", "t2", "t3"])
    df["visitors"] = [1000, 1010, 990, 1005, 1020, 980, 1000, 995, 1015, 1003, 997, 1008]
    df["conversions"] = [100, 130, 115, 120, 105, 118, 140, 125, 98, 150, 110, 112]
    return df


# raw_term -> (estimate, std. error, z, p) from summary(glm(...))
R_TERMS = {
    "C(t1)[T.B]:C(t2)[T.B]": (-0.35732773863399259, 0.11341839527298093, -3.1505271942347512, 0.0016297608369354127),
    "C(t1)[T.B]:C(t3)[T.B]": (-0.14014577669374426, 0.13827046607316698, -1.01356262601722147, 0.31079149887701224),
    "C(t1)[T.B]:C(t3)[T.C]": (0.10529602738704430, 0.13975578887817883, 0.75342873617083495, 0.45119232008663479),
    "C(t2)[T.B]:C(t3)[T.B]": (0.16655743471403267, 0.13831773396359343, 1.2041654380910565, 0.22852564155298619),
    "C(t2)[T.B]:C(t3)[T.C]": (-0.15087491706286540, 0.13926848754513776, -1.0833385191604521, 0.27865819393186703),
}
# pair -> (wald chi2, df, p)
R_WALD = {
    ("t1", "t2"): (9.9258216016126948, 1, 0.0016297608369354108),
    ("t1", "t3"): (3.1836786669326225, 2, 0.20355086927573601),
    ("t2", "t3"): (5.2932393991193427, 2, 0.070890439487854506),
}
R_BH = [0.0081488041846770644, 0.38848937359626529, 0.45119232008663479,
        0.38848937359626529, 0.38848937359626529]


class TestAgainstR:
    def test_terms_match_glm(self, engine):
        results, warnings = engine.screen_pairwise_interactions(
            three_test_df(), ["t1", "t2", "t3"])
        assert warnings == []
        assert [r.raw_term for r in results] == list(R_TERMS)
        for r in results:
            coef, se, z, p = R_TERMS[r.raw_term]
            assert r.coefficient == pytest.approx(coef, **TOL)
            assert r.std_err == pytest.approx(se, **TOL)
            assert r.z_score == pytest.approx(z, **TOL)
            assert r.p_value == pytest.approx(p, **TOL)

    def test_pair_wald_test_matches(self, engine):
        results, _ = engine.screen_pairwise_interactions(
            three_test_df(), ["t1", "t2", "t3"])
        for r in results:
            chi2, df, p = R_WALD[tuple(r.test_pair)]
            assert r.pair_chi2 == pytest.approx(chi2, **TOL)
            assert r.pair_df == df
            assert r.pair_p_value == pytest.approx(p, **TOL)

    def test_q_values_and_significance(self, engine):
        results, _ = engine.screen_pairwise_interactions(
            three_test_df(), ["t1", "t2", "t3"], alpha=0.05)
        assert [r.q_value for r in results] == pytest.approx(R_BH, **TOL)
        assert [r.is_significant for r in results] == [True, False, False, False, False]
        assert results[0].conclusion.startswith("Negative interaction")
        assert all(r.conclusion.startswith("No significant interaction")
                   for r in results[1:])

    def test_zero_cell_uses_haldane_correction(self, engine):
        df = pd.DataFrame({
            "x": ["A", "B", "A", "B"], "y": ["A", "A", "B", "B"],
            "visitors": [500] * 4, "conversions": [0, 12, 9, 15],
        })
        results, warnings = engine.screen_pairwise_interactions(df, ["x", "y"])
        assert len(warnings) == 1 and "0.5 was added" in warnings[0]
        (r,) = results
        assert r.risk_flags == ["continuity_correction_applied"]
        assert r.coefficient == pytest.approx(-2.7413130749660839, **TOL)
        assert r.std_err == pytest.approx(1.5026372456659682, **TOL)
        assert r.p_value == pytest.approx(0.068101506984040369, **TOL)


class TestMatchesFactorialModelForTwoTests:
    @pytest.mark.parametrize("levels", [("AB", "AB"), ("ABC", "XYZ"), ("ctrl,v1,v2".split(","), "AB")])
    def test_interaction_terms_identical(self, engine, levels):
        rng = np.random.default_rng(7)
        combos = list(itertools.product(*levels))
        df = pd.DataFrame(combos, columns=["t1", "t2"])
        df["visitors"] = rng.integers(800, 1200, len(df))
        df["conversions"] = (
            df["visitors"] * rng.uniform(0.08, 0.15, len(df))).astype(int)

        factorial, _ = engine.run_interaction_analysis(df, ["t1", "t2"])
        factorial = [r for r in factorial if ":" in r.raw_term]
        screen, _ = engine.screen_pairwise_interactions(df, ["t1", "t2"])

        assert [r.raw_term for r in screen] == [r.raw_term for r in factorial]
        assert [r.term for r in screen] == [r.term for r in factorial]
        # Both are the MLE: the closed form exactly, IRLS to ~1e-11 relative.
        for s, f in zip(screen, factorial):
            for key in ("coefficient", "std_err", "z_score", "p_value"):
                assert getattr(s, key) == pytest.approx(
                    getattr(f, key), rel=1e-9, abs=1e-12)


class TestConsumerContract:
    """Consumers render these rows with the same code as run_interaction_analysis."""

    def test_rows_have_factorial_keys_and_are_interactions(self, engine):
        factorial, _ = engine.run_interaction_analysis(
            three_test_df(), ["t1", "t2", "t3"])
        screen, _ = engine.screen_pairwise_interactions(
            three_test_df(), ["t1", "t2", "t3"])
        for r in screen:
            assert set(factorial[0].model_dump()) <= set(r.model_dump())
            assert ":" in r.raw_term and r.is_interaction is True
            assert r.term != "Baseline (Control Group)"

    def test_json_serializable(self, engine):
        import json
        results, warnings = engine.screen_pairwise_interactions(
            three_test_df(), ["t1", "t2", "t3"])
        json.loads(to_json({"results": results, "warnings": warnings}))


class TestScaleAndEdgeCases:
    def test_no_test_limit(self, engine):
        cols = [f"t{i}" for i in range(InteractionEngine.MAX_TESTS + 2)]
        df = pd.DataFrame(list(itertools.product("AB", repeat=len(cols))), columns=cols)
        df["visitors"] = 500
        df["conversions"] = 50
        results, warnings = engine.screen_pairwise_interactions(df, cols)
        assert warnings == []
        assert len(results) == len(cols) * (len(cols) - 1) // 2
        assert all(r.coefficient == pytest.approx(0.0, abs=1e-12) for r in results)

    def test_missing_combination_skips_pair(self, engine):
        df = three_test_df()
        df = df[~((df["t1"] == "B") & (df["t3"] == "C"))]
        results, warnings = engine.screen_pairwise_interactions(df, ["t1", "t2", "t3"])
        assert {tuple(r.test_pair) for r in results} == {("t1", "t2"), ("t2", "t3")}
        assert len(
            warnings) == 1 and "Skipped t1 x t3" in warnings[0] and "B / C" in warnings[0]

    def test_single_variant_test_skips_pair(self, engine):
        df = three_test_df()
        df["t2"] = "A"
        results, warnings = engine.screen_pairwise_interactions(df, ["t1", "t2", "t3"])
        assert {tuple(r.test_pair) for r in results} == {("t1", "t3")}
        assert len(warnings) == 2

    def test_rows_with_repeated_combinations_are_summed(self, engine):
        df = three_test_df()
        split = pd.concat([df.assign(visitors=df["visitors"] - 300, conversions=df["conversions"] - 30),
                           df.assign(visitors=300, conversions=30)])
        a, _ = engine.screen_pairwise_interactions(df, ["t1", "t2", "t3"])
        b, _ = engine.screen_pairwise_interactions(split, ["t1", "t2", "t3"])
        assert [r.coefficient for r in a] == pytest.approx(
            [r.coefficient for r in b], **TOL)

    @pytest.mark.parametrize("cols", [[], ["t1"], ["t1", "t1"]])
    def test_invalid_test_cols(self, engine, cols):
        with pytest.raises(ValueError):
            engine.screen_pairwise_interactions(three_test_df(), cols)

    def test_shares_data_validation(self, engine):
        df = three_test_df()
        df.loc[0, "conversions"] = df.loc[0, "visitors"] + 1
        with pytest.raises(ValueError, match="more conversions than visitors"):
            engine.screen_pairwise_interactions(df, ["t1", "t2"])


class TestBenjaminiHochberg:
    def test_matches_r(self):
        # p.adjust(c(.01, .04, .03, .005), "BH")
        assert benjamini_hochberg([0.01, 0.04, 0.03, 0.005]
                                  ) == pytest.approx([0.02, 0.04, 0.04, 0.02])

    def test_capped_at_one_and_nan_passthrough(self):
        q = benjamini_hochberg([0.9, np.nan, 0.95])
        assert q[0] == pytest.approx(0.95) and np.isnan(
            q[1]) and q[2] == pytest.approx(0.95)

    def test_empty(self):
        assert benjamini_hochberg([]).shape == (0,)
