"""
InteractionEngine.run_interaction_analysis: the output contract consumers rely on and the
native binomial GLM (foe.stats.glm) behind it.

The pinned rows are the output of the statsmodels + patsy implementation this
replaced (statsmodels 0.14.6, patsy 1.0.2), which agree with R's
glm(cbind(conversions, visitors - conversions) ~ t1 * t2 ..., binomial) at
glm.control(epsilon = 1e-15) to 2e-11 relative (R 4.6.1). Consumers read these
rows, so keys, raw_term strings, term labels, row order and conclusions must
not change.

Two deliberate changes from the statsmodels version:
- fit_warnings is empty for a clean fit. statsmodels flagged perfect
  separation on every saturated fit (one row per variant combination), since
  its check is "fitted == observed".
- A term the data cannot estimate (missing variant combinations) is nan with
  a warning, as R reports NA, instead of statsmodels' coefficient 0 and
  standard error 0.
"""

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest

from foe.interaction import InteractionEngine
from foe.schemas import to_json

TOL = dict(rel=1e-8, abs=1e-12)
KEYS = {
    "term", "raw_term", "is_interaction", "coefficient", "std_err",
    "z_score", "p_value", "is_significant", "conclusion", "risk_flags",
    "analysis_settings", "schema_version",
}
SEPARATION = (
    "Perfect separation detected — one or more variant combinations may have a 0% or "
    "100% conversion rate. Affected coefficient estimates and p-values should be "
    "treated with caution."
)


@pytest.fixture
def engine() -> InteractionEngine:
    return InteractionEngine()


def two():
    return pd.DataFrame({
        "t1": list("AABB"), "t2": list("ABAB"),
        "visitors": [25000, 24800, 25100, 24900], "conversions": [750, 810, 830, 960],
    })


def three_level():
    return pd.DataFrame({
        "t1": ["A", "A", "B", "B", "C", "C"], "t2": ["A", "B"] * 3,
        "visitors": [12000, 11900, 12100, 12050, 11950, 12000],
        "conversions": [360, 410, 420, 400, 350, 420],
    })


def three_tests():
    df = pd.DataFrame(list(itertools.product("AB", repeat=3)),
                      columns=["t1", "t2", "t3"])
    df["visitors"] = [8120, 8410, 8730, 8005, 8650, 8300, 8890, 8215]
    df["conversions"] = [244, 281, 262, 290, 301, 268, 329, 301]
    return df


def four_tests():
    df = pd.DataFrame(list(itertools.product("AB", repeat=4)),
                      columns=["t1", "t2", "t3", "t4"])
    df["visitors"] = [5000 + 37 * i for i in range(16)]
    df["conversions"] = [150, 171, 160, 183, 149, 177,
        158, 190, 166, 172, 151, 188, 162, 175, 170, 199]
    return df


# (raw_term, term, coefficient, std_err, z_score, p_value, is_significant,
#  conclusion up to its first ":")
TWO = [
    ('Intercept', 'Baseline (Control Group)', -3.476098689835274,
     0.03707519988758048, -93.75805660860927, 0.0, True, 'Baseline Group'),
    ('C(t1)[T.B]', 't1 (B)', 0.10052809190526944, 0.05119172643353522,
     1.963756624535609, 0.04955832246726079, True, 'Significant positive effect'),
    ('C(t2)[T.B]', 't2 (B)', 0.08774058166801701, 0.051486137774621084,
     1.7041593224976128, 0.08835132634391771, False, 'Inconclusive'),
    ('C(t1)[T.B]:C(t2)[T.B]', 't1 (B) & t2 (B) — Clash/Synergy', 0.07145732161190077,
     0.07057111698533824, 1.0125576108813277, 0.31127151568869893, False, 'No significant interaction'),
]
THREE_LEVEL = [
    ('Intercept', 'Baseline (Control Group)', -3.4760986898352715,
     0.05351344158838447, -64.95748706601198, 0.0, True, 'Baseline Group'),
    ('C(t1)[T.B]', 't1 (B)', 0.15072014473046952, 0.07300861079310135,
     2.0644160064570247, 0.03897829012790934, True, 'Significant positive effect'),
    ('C(t1)[T.C]', 't1 (C)', -0.024728532775726286, 0.07620392499225191, - \
     0.3245047125622542, 0.7455559550273858, False, 'Inconclusive'),
    ('C(t2)[T.B]', 't2 (B)', 0.14302347869082274, 0.07341488284256775,
     1.9481537414903318, 0.05139656998064032, False, 'Inconclusive'),
    ('C(t1)[T.B]:C(t2)[T.B]', 't1 (B) & t2 (B) — Clash/Synergy', -0.18924184547188663,
     0.10218684236219248, -1.8519198861349992, 0.06403732788598956, False, 'No significant interaction'),
    ('C(t1)[T.C]:C(t2)[T.B]', 't1 (C) & t2 (B) — Clash/Synergy', 0.04102370407060127,
     0.10392498709726332, 0.39474341269060936, 0.693032260440793, False, 'No significant interaction'),
]
THREE_TESTS = [
    ('Intercept', 'Baseline (Control Group)', -3.4744072144658147,
     0.06500252810242971, -53.45033979279871, 0.0, True, 'Baseline Group'),
    ('C(t1)[T.B]', 't1 (B)', 0.15162042902068676, 0.08756347765619721,
     1.731548735604107, 0.08335394046743706, False, 'Inconclusive'),
    ('C(t2)[T.B]', 't2 (B)', -0.0012979140278435376, 0.090333903889181, - \
     0.014367961219032234, 0.9885364199948232, False, 'Inconclusive'),
    ('C(t3)[T.B]', 't3 (B)', 0.10956869005298531, 0.08892167273551584,
     1.2321933076864278, 0.2178768826280446, False, 'Inconclusive'),
    ('C(t1)[T.B]:C(t2)[T.B]', 't1 (B) & t2 (B) — Clash/Synergy', 0.06517016549585891,
     0.12148485754706588, 0.5364468198895535, 0.5916497805142829, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t3)[T.B]', 't1 (B) & t3 (B) — Clash/Synergy', -0.18698376602851313,
     0.12330832541728051, -1.5163920635184387, 0.12942024468864832, False, 'No significant interaction'),
    ('C(t2)[T.B]:C(t3)[T.B]', 't2 (B) & t3 (B) — Clash/Synergy', 0.0850955966239324,
     0.12417666006258633, 0.6852785103178273, 0.4931681897203416, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t2)[T.B]:C(t3)[T.B]', 't1 (B) & t2 (B) & t3 (B) — Clash/Synergy', -0.018044343867783932,
     0.171238611562229, -0.10537543900387515, 0.916077904379583, False, 'No significant interaction'),
]
FOUR_TESTS = [
    ('Intercept', 'Baseline (Control Group)', -3.4760986898352817,
     0.08290266722802277, -41.9298776030247, 0.0, True, 'Baseline Group'),
    ('C(t1)[T.B]', 't1 (B)', 0.04522554002700866, 0.11441975525615464,
     0.3952598913165039, 0.6926510965696857, False, 'Inconclusive'),
    ('C(t2)[T.B]', 't2 (B)', -0.03694817563283235, 0.11740656556256106, - \
     0.3147028060636371, 0.7529873135061677, False, 'Inconclusive'),
    ('C(t3)[T.B]', 't3 (B)', 0.05142895198798229, 0.1154398217122749,
     0.4455044301451287, 0.6559552589778974, False, 'Inconclusive'),
    ('C(t4)[T.B]', 't4 (B)', 0.12773472299446986, 0.11369394466576786,
     1.123496272118787, 0.26122678295831014, False, 'Inconclusive'),
    ('C(t1)[T.B]:C(t2)[T.B]', 't1 (B) & t2 (B) — Clash/Synergy', -0.016642432183589437,
     0.1623745408892301, -0.10249409847411177, 0.9183644969173806, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t3)[T.B]', 't1 (B) & t3 (B) — Clash/Synergy', -0.16333705700819692,
     0.1623561047197911, -1.00604197969703, 0.31439537666639383, False, 'No significant interaction'),
    ('C(t2)[T.B]:C(t3)[T.B]', 't2 (B) & t3 (B) — Clash/Synergy', -0.0056990173169149776,
     0.1635982521863577, -0.03483544133725295, 0.9722109596722226, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t4)[T.B]', 't1 (B) & t4 (B) — Clash/Synergy', -0.0982527345214715,
     0.15859714877767447, -0.6195113548933007, 0.5355795439257136, False, 'No significant interaction'),
    ('C(t2)[T.B]:C(t4)[T.B]', 't2 (B) & t4 (B) — Clash/Synergy', 0.042669962267534466,
     0.16027214506155898, 0.26623442427344657, 0.7900586726860993, False, 'No significant interaction'),
    ('C(t3)[T.B]:C(t4)[T.B]', 't3 (B) & t4 (B) — Clash/Synergy', 0.0037326624808926567,
     0.15826312334002185, 0.023585168813288135, 0.9811835024341976, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t2)[T.B]:C(t3)[T.B]', 't1 (B) & t2 (B) & t3 (B) — Clash/Synergy', 0.1533913787902529,
     0.2285367385867285, 0.6711891477003891, 0.5021000411991141, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t2)[T.B]:C(t4)[T.B]', 't1 (B) & t2 (B) & t4 (B) — Clash/Synergy', 0.0005042461099896596,
     0.22400628643797135, 0.002251035531225095, 0.998203935020642, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t3)[T.B]:C(t4)[T.B]', 't1 (B) & t3 (B) & t4 (B) — Clash/Synergy', 0.18594747506113424,
     0.22270796892650968, 0.8349385787919162, 0.40375229189212736, False, 'No significant interaction'),
    ('C(t2)[T.B]:C(t3)[T.B]:C(t4)[T.B]', 't2 (B) & t3 (B) & t4 (B) — Clash/Synergy', 0.00930481674228345,
     0.2231481243039636, 0.04169793840439723, 0.9667394974484559, False, 'No significant interaction'),
    ('C(t1)[T.B]:C(t2)[T.B]:C(t3)[T.B]:C(t4)[T.B]', 't1 (B) & t2 (B) & t3 (B) & t4 (B) — Clash/Synergy', - \
     0.11562953204983159, 0.31287823955087674, -0.36956719078902006, 0.7117050008997668, False, 'No significant interaction'),
]


CASES = {
    "two": (two, ["t1", "t2"], TWO),
    "three_level": (three_level, ["t1", "t2"], THREE_LEVEL),
    "three_tests": (three_tests, ["t1", "t2", "t3"], THREE_TESTS),
    "four_tests": (four_tests, ["t1", "t2", "t3", "t4"], FOUR_TESTS),
}


class TestContract:
    @pytest.mark.parametrize("case", CASES)
    def test_matches_pinned_output(self, engine, case):
        make, cols, expected = CASES[case]
        results, warnings = engine.run_interaction_analysis(make(), cols)
        assert warnings == []
        assert [r.raw_term for r in results] == [e[0] for e in expected]
        for r, (raw, term, coef, se, z, p, sig, conclusion) in zip(results, expected):
            assert set(r.model_dump()) == KEYS
            assert r.risk_flags == []
            assert r.term == term
            assert r.is_interaction is (":" in raw)
            assert r.coefficient == pytest.approx(coef, **TOL)
            assert r.std_err == pytest.approx(se, **TOL)
            assert r.z_score == pytest.approx(z, **TOL)
            assert r.p_value == pytest.approx(p, rel=1e-8, abs=1e-300)
            assert r.is_significant is sig
            assert r.conclusion.split(":")[0] == conclusion

    def test_json_serializable(self, engine):
        results, warnings = engine.run_interaction_analysis(
            three_tests(), ["t1", "t2", "t3"])
        json.loads(to_json({"results": results, "warnings": warnings}))

    def test_repeated_combinations_are_summed(self, engine):
        df = two()
        split = pd.concat([
            df.assign(visitors=df["visitors"] - 1000,
                      conversions=df["conversions"] - 40),
            df.assign(visitors=1000, conversions=40),
        ])
        a, _ = engine.run_interaction_analysis(df, ["t1", "t2"])
        b, wb = engine.run_interaction_analysis(split, ["t1", "t2"])
        assert wb == []
        for x, y in zip(a, b):
            assert x.raw_term == y.raw_term
            assert x.coefficient == pytest.approx(y.coefficient, rel=1e-10)
            assert x.std_err == pytest.approx(y.std_err, rel=1e-10)

    def test_three_by_three_column_order(self, engine):
        df = pd.DataFrame(list(itertools.product("ABC", "XYZ")), columns=["a", "b"])
        df["visitors"] = 1000
        df["conversions"] = [90, 95, 100, 105, 110, 98, 102, 93, 97]
        results, _ = engine.run_interaction_analysis(df, ["a", "b"])
        assert [r.raw_term for r in results] == [
            "Intercept", "C(a)[T.B]", "C(a)[T.C]", "C(b)[T.Y]", "C(b)[T.Z]",
            "C(a)[T.B]:C(b)[T.Y]", "C(a)[T.C]:C(b)[T.Y]",
            "C(a)[T.B]:C(b)[T.Z]", "C(a)[T.C]:C(b)[T.Z]",
        ]

    def test_reference_level_is_alphabetically_first(self, engine):
        # Labels are compared as strings: "10" sorts before "9", and numeric
        # labels behave the same as their string form.
        for labels in (["10", "10", "9", "9"], [10, 10, 9, 9]):
            results, _ = engine.run_interaction_analysis(
                two().assign(t1=labels), ["t1", "t2"])
            assert results[1].raw_term == "C(t1)[T.9]"


class TestSeparation:
    def test_zero_rate_combination_matches_r(self, engine):
        # R: glm(..., binomial) with default control stops after 21 iterations.
        df = two().assign(conversions=[0, 810, 830, 960])
        results, warnings = engine.run_interaction_analysis(df, ["t1", "t2"])
        assert warnings == [SEPARATION]
        assert all(r.risk_flags == ["separation"] for r in results)
        r_coef = [-31.819830032397935, 28.444259434467934,
            28.431471924230678, -28.272274020950761]
        assert [r.coefficient for r in results] == pytest.approx(r_coef, rel=1e-6)
        assert all(r.std_err > 1e4 and r.p_value > 0.999 for r in results)
        assert not any(r.is_significant for r in results)

    def test_full_rate_combination_matches_r(self, engine):
        df = two().assign(visitors=[100, 24800, 25100, 24900],
                 conversions=[100, 810, 830, 960])
        results, warnings = engine.run_interaction_analysis(df, ["t1", "t2"])
        assert warnings == [SEPARATION]
        r_coef = [27.311165722363452, -30.686736320293445, - \
            30.699523830530694, 30.858721733810615]
        assert [r.coefficient for r in results] == pytest.approx(r_coef, rel=1e-6)
        assert all(r.std_err > 1e4 and r.p_value > 0.999 for r in results)

    def test_separation_on_summed_combination(self, engine):
        # Rows are summed per combination before the check: two rows for A/A,
        # each with conversions, are not a 0% combination.
        df = pd.concat([two(), two().iloc[[0]].assign(conversions=0)])
        results, warnings = engine.run_interaction_analysis(df, ["t1", "t2"])
        assert warnings == []
        assert all(r.risk_flags == [] for r in results)


class TestNotEstimable:
    def test_missing_combination_matches_r(self, engine):
        # R: the three-way term is NA; the others, from glm(...) on the 7 cells.
        df = three_tests().iloc[:-1]
        results, warnings = engine.run_interaction_analysis(df, ["t1", "t2", "t3"])
        r_terms = [
            (-3.4744072144658115775, 0.065002528103149104),
            (0.1516204290206876470, 0.087563477656757413),
            (-0.0012979140278465866, 0.090333903890191816),
            (0.1095686900529856400, 0.088921672736103463),
            (0.0651701654958574683, 0.121484857547841246),
            (-0.1869837660285143255, 0.123308325417813572),
            (0.0850955966239314993, 0.124176660063374189),
        ]
        for r, (coef, se) in zip(results, r_terms):
            assert r.coefficient == pytest.approx(coef, **TOL)
            assert r.std_err == pytest.approx(se, **TOL)
        last = results[-1]
        assert last.raw_term == "C(t1)[T.B]:C(t2)[T.B]:C(t3)[T.B]"
        assert all(math.isnan(getattr(last, k))
                   for k in ("coefficient", "std_err", "z_score", "p_value"))
        assert last.is_significant is False
        assert last.conclusion.startswith("Not estimable")
        assert len(warnings) == 1 and warnings[0].startswith(
            "Not estimable: t1 (B) & t2 (B) & t3 (B)")
        assert last.risk_flags == ["term_not_estimable"]
        assert all(r.risk_flags == [] for r in results[:-1])

    def test_confounded_terms_without_zero_columns(self, engine):
        # Only A/A and B/B: t2's effect and the interaction are confounded
        # with t1's, though none of their columns is all zeros. R: NA for both.
        df = pd.DataFrame({"t1": ["A", "B"], "t2": ["A", "B"], "visitors": [
                          1000, 1000], "conversions": [100, 120]})
        results, warnings = engine.run_interaction_analysis(df, ["t1", "t2"])
        assert results[1].coefficient == pytest.approx(
            np.log(120 / 880) - np.log(100 / 900), **TOL)
        assert [math.isnan(r.coefficient)
                           for r in results] == [False, False, True, True]
        assert warnings == [
            "Not estimable: t2 (B), t1 (B) & t2 (B) — Clash/Synergy. Some variant "
            "combinations have no data, so these terms cannot be separated from the "
            "others and were left out of the model."
        ]

    def test_single_variant_test_has_no_terms(self, engine):
        results, warnings = engine.run_interaction_analysis(
            two().assign(t2="A"), ["t1", "t2"])
        assert [r.raw_term for r in results] == ["Intercept", "C(t1)[T.B]"]
        assert warnings == []


class TestLabels:
    def test_variant_names_with_colon_and_bracket(self, engine):
        # The old name parser split "a:b]" into an interaction term.
        df = two().assign(t1=["ctrl", "ctrl", "a:b]", "a:b]"])
        results, _ = engine.run_interaction_analysis(df, ["t1", "t2"])
        main = results[1]
        assert main.raw_term == "C(t1)[T.ctrl]"
        assert results[3].raw_term == "C(t1)[T.ctrl]:C(t2)[T.B]"
        df = two().assign(t2=["ctrl", "a:b]", "ctrl", "a:b]"])
        results, _ = engine.run_interaction_analysis(df, ["t1", "t2"])
        assert results[2].term == "t2 (ctrl)"
        assert results[2].is_interaction is False
        assert results[2].conclusion.split(
            ":")[0] in {"Inconclusive", "Significant positive effect", "Significant negative effect"}

    def test_column_names_with_spaces(self, engine):
        df = two().rename(columns={"t1": "hero test", "t2": "cart test"})
        results, _ = engine.run_interaction_analysis(df, ["hero test", "cart test"])
        expected, _ = engine.run_interaction_analysis(two(), ["t1", "t2"])
        assert results[3].term == "hero test (B) & cart test (B) — Clash/Synergy"
        assert results[3].coefficient == pytest.approx(
            expected[3].coefficient, rel=1e-12)


class TestValidation:
    def test_too_many_tests(self, engine):
        df = pd.DataFrame(list(itertools.product("AB", repeat=5)),
                          columns=[f"t{i}" for i in range(5)])
        df["visitors"], df["conversions"] = 100, 10
        with pytest.raises(ValueError, match="maximum is 4"):
            engine.run_interaction_analysis(df, list(df.columns[:5]))

    def test_conversions_above_visitors(self, engine):
        df = two()
        df.loc[0, "conversions"] = 30000
        with pytest.raises(ValueError, match="more conversions than visitors"):
            engine.run_interaction_analysis(df, ["t1", "t2"])
