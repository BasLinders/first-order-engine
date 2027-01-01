"""
Conclusion texts against their fields (roadmap item C1.7(b)).

docs/dev/design/calibrated-statements.md, section 5: a text names no action,
reads no absence of effect into a non-significant result, uses direction and
significance words only as the fields allow, and quotes numbers that cannot
round to the impossible. Three layers:

1. vocabulary: no generator, over a grid of inputs, uses a banned phrase;
2. consistency: each text agrees with the inputs it was built from;
3. end to end: each engine's own conclusion agrees with its own result.
"""

import itertools
import math
import re

import numpy as np
import pandas as pd
import pytest

from foe.bayesian.engine import LOSER_THRESHOLD, STRONG_THRESHOLD, BayesianEngine
from foe.behavioral.engine import BehavioralEngine
from foe.continuous.engine import ContinuousMetricEngine
from foe.continuous.monetary import (
    generate_monetary_conclusion as continuous_monetary_conclusion,
)
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisUnit,
    BusinessCaseInput,
    ContinuousMetricConfig,
    ExperimentInput,
)

from foe.core.wording import fmt_p_value, fmt_probability
from foe.frequentist import BoschlooEngine, FrequentistEngine
from foe.frequentist.confidence import _generate_ni_conclusion
from foe.frequentist.monetary import (
    generate_monetary_conclusion as frequentist_monetary_conclusion,
)
from foe.interaction.engine import InteractionEngine
from foe.pretest.conclusions import (
    generate_mde_table_conclusion,
    generate_power_conclusion,
    generate_sample_size_conclusion,
)
from foe.pretest.forecasting import TrafficForecastingEngine as PretestForecasting
from foe.sequential.engine import SequentialEngine
from foe.srm.engine import SRMEngine

BANNED = [
    r"confident", r"\bsafe", r"clear winner", r"recommend", r"roll(ed|ing)? ?out",
    r"discard", r"deploy", r"\bflat\b", r"random chance", r"similarly",
    r"worst.case", r"strong winner", r"clear loser", r"asymmetric", r"minimal",
    r"heavily", r"collect more data", r"(?<![\d.])100\.0%", r"(?<![\d.])0\.0%",
    r"p ?= ?0\.0000", r"p ?= ?1\.0000\b(?!.)",
]
_BANNED = re.compile("|".join(BANNED), re.IGNORECASE)

PROBS = [0.0, 0.0004, 0.05, 0.10, 0.1001, 0.5, 0.9499, 0.95, 0.9996, 1.0]
INF = float("inf")


def assert_clean(text: str):
    hit = _BANNED.search(text)
    assert hit is None, f"banned phrase {hit.group(0)!r} in: {text}"


# --------------------------------------------------------------------- #
#  Grids of every generator
# --------------------------------------------------------------------- #

def bayesian_probability_texts():
    for p, pb, n in itertools.product(PROBS, (0.0003, 0.4, 0.9997), (1, 3)):
        yield (p, n), BayesianEngine._generate_probability_conclusion("B", p, pb, n)


def bayesian_monetary_texts():
    for p, (up, risk), n in itertools.product(
        PROBS, ((1200.0, 30.0), (40.0, 900.0), (0.0, 0.0)), (1, 2)
    ):
        yield (p, n), BayesianEngine.generate_bayesian_conclusion("B", p, up, risk, 183, n)


CIS = [None, (-0.0031, 0.0052), (0.004, INF), (-INF, -0.002), (0.01, 0.03)]


def frequentist_texts():
    for sig, (lift, diff), fpr, ci in itertools.product(
        (True, False),
        ((0.2, 0.02), (-0.2, -0.02), (None, 0.03)),
        (None, 0.04, 0.4),
        CIS,
    ):
        text = FrequentistEngine.generate_conclusion_statement(
            "B", sig, lift, false_positive_risk=fpr, absolute_diff=diff,
            ci_diff=ci, alpha=0.05,
        )
        yield (sig, diff, ci), text


def boschloo_texts():
    for sig, (diff, uplift), ci in itertools.product(
        (True, False), ((0.1, 0.5), (-0.1, -0.4), (0.13, None)), CIS
    ):
        text = BoschlooEngine.generate_conclusion_statement(
            "B", sig, diff, uplift, ci_diff=ci, alpha=0.05
        )
        yield (sig, diff, ci), text


def ni_texts():
    for ok, bound in ((True, -0.004), (False, -0.031)):
        yield (ok, bound), _generate_ni_conclusion(ok, 0.02, bound, 0.05)


def sequential_texts():
    for llr, diff in itertools.product((5.0, 0.3, -2.0), (0.01, -0.01, None)):
        text = SequentialEngine.generate_sequential_conclusion(
            "B", current_llr=llr, upper_bound=3.0, lower_bound=-1.6,
            days_elapsed=12, observed_diff=diff,
        )
        yield (llr, diff), text


def continuous_texts():
    for sig, label, dist_p, unit in itertools.product(
        (True, False), ("B", None), (None, 0.01, 0.4),
        (AnalysisUnit.PER_TRANSACTION, AnalysisUnit.PER_VISITOR),
    ):
        text = ContinuousMetricEngine.generate_continuous_conclusion(
            "revenue", sig, "Welch's ANOVA", 0.012 if sig else 0.31, unit=unit,
            highest_mean_label=label, distribution_test="Kruskal-Wallis",
            distribution_p_value=dist_p,
        )
        yield (sig, label), text


MONETARY = [
    {"point_estimate": 5000.0, "ci_low": 1200.0,
        "ci_high": 8800.0, "projection_period": 183},
    {"point_estimate": -5000.0, "ci_low": -8800.0,
        "ci_high": -1200.0, "projection_period": 183},
    {"point_estimate": 900.0, "ci_low": -300.0, "ci_high": 2100.0, "projection_period": 183},
    {"point_estimate": -900.0, "ci_low": -2100.0,
        "ci_high": 300.0, "projection_period": 183},
]


def continuous_monetary_texts():
    for m, sig in itertools.product(MONETARY, (True, False)):
        yield (m, sig), continuous_monetary_conclusion("B", m, sig)


def frequentist_monetary_texts():
    cases = [
        (MONETARY[0], AlternativeHypothesis.TWO_SIDED),
        (MONETARY[1], AlternativeHypothesis.TWO_SIDED),
        (MONETARY[2], AlternativeHypothesis.TWO_SIDED),
        ({**MONETARY[0], "ci_high": INF}, AlternativeHypothesis.GREATER),
        ({**MONETARY[1], "ci_low": -INF}, AlternativeHypothesis.LESS),
        ({**MONETARY[3], "ci_low": -INF}, AlternativeHypothesis.LESS),
    ]
    for (m, alt), sig in itertools.product(cases, (True, False)):
        yield (m, alt, sig), frequentist_monetary_conclusion("B", m, sig, alt)


def behavioral_texts():
    for sig, lift, p in ((True, 0.12, 0.003), (True, -0.08, 0.00001), (False, 0.03, 0.42)):
        yield (sig, lift, p), BehavioralEngine.generate_behavioral_conclusion(
            "sessions", sig, lift, p, "B"
        )


def interaction_texts():
    for inter, coef, p, label in itertools.product(
        (True, False), (0.12, -0.12), (0.001, 0.3), ("p", "q")
    ):
        text = InteractionEngine.generate_interaction_conclusion(
            "t1 (B)", coef, p, 0.05, is_interaction=inter, p_label=label
        )
        yield (inter, coef, p, label), text


def srm_texts():
    for mismatch, p, sev in ((True, 1e-9, 0.04), (True, 0.0004, -0.02), (False, 0.62, 0.001)):
        yield (mismatch, p), SRMEngine.generate_srm_conclusion(mismatch, p, sev)


def pretest_texts():
    yield None, generate_sample_size_conclusion(12000, 2, 0.05, 0.8, 0.05)
    yield None, generate_power_conclusion(0.62, 0.8, 0.05, "visitors")
    yield None, generate_power_conclusion(0.91, 0.8, 0.05, "visitors")
    rows = [{"MDE": m} for m in (12.0, 8.0, 6.5, 5.6, 5.0, 4.6)]
    yield None, generate_mde_table_conclusion(rows)
    yield None, PretestForecasting.generate_forecast_conclusion(
        120000, 3600, 28, 0.95, True, "visitors"
    )
    yield None, PretestForecasting.generate_forecast_conclusion(0, 0, 28, 0.95, True, "visitors")


GENERATORS = [
    bayesian_probability_texts, bayesian_monetary_texts, frequentist_texts,
    boschloo_texts, ni_texts, sequential_texts, continuous_texts,
    continuous_monetary_texts, frequentist_monetary_texts, behavioral_texts,
    interaction_texts, srm_texts, pretest_texts,
]


# --------------------------------------------------------------------- #
#  1. Vocabulary
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("generator", GENERATORS, ids=lambda g: g.__name__)
def test_no_banned_phrase(generator):
    texts = list(generator())
    assert texts
    for _, text in texts:
        assert_clean(text)


def test_banned_list_catches_the_old_wording():
    old = [
        "Strong Winner: ... You can confidently roll this out.",
        "Inconclusive / Flat: ...",
        "... allowing for a safe rollout.",
        "Highly recommended to deploy together.",
        "has a 100.0% probability",
        "is likely due to random chance",
    ]
    for text in old:
        assert _BANNED.search(text), text
    for text in ("probability 10.0%", "probability 100.0%"[:-6] + "99.9%", "p = 0.0496"):
        assert _BANNED.search(text) is None, text


# --------------------------------------------------------------------- #
#  2. Consistency with the inputs
# --------------------------------------------------------------------- #

def _pp(x):
    return f"{x * 100:+.2f}"


def _band(p):
    if p >= STRONG_THRESHOLD:
        return "Likely better"
    if p <= LOSER_THRESHOLD:
        return "Likely worse"
    return "Inconclusive"


@pytest.mark.parametrize("generator", [bayesian_probability_texts, bayesian_monetary_texts])
def test_bayesian_texts_match_their_probability(generator):
    for (p, n), text in generator():
        assert text.startswith(_band(p)), text
        assert f"probability {fmt_probability(p)} under the priors used" in text
        assert ("not corrected for multiplicity" in text) is (n > 1), text


def test_bayesian_probabilities_never_round_to_certainty():
    assert fmt_probability(0.9996) == "> 99.9%"
    assert fmt_probability(0.0004) == "< 0.1%"
    assert fmt_probability(0.95) == "95.0%"


@pytest.mark.parametrize("generator", [frequentist_texts, boschloo_texts])
def test_frequentist_texts_match_sign_significance_and_interval(generator):
    for (sig, diff, ci), text in generator():
        assert text.startswith("Significant") is sig, text
        if sig:
            assert ("better" in text) is (diff > 0), text
            assert ("worse" in text) is (diff < 0), text
        else:
            assert text.startswith("Inconclusive:")
            assert "better" not in text and "worse" not in text
        if ci is None:
            assert "interval" not in text and "bound" not in text
        elif math.isinf(ci[1]):
            assert f"lower bound for the difference is {_pp(ci[0])}" in text
        elif math.isinf(ci[0]):
            assert f"upper bound for the difference is {_pp(ci[1])}" in text
        else:
            assert f"interval for the difference is {_pp(ci[0])} to {_pp(ci[1])}" in text


def test_ni_texts_quote_bound_and_margin():
    for (ok, bound), text in ni_texts():
        assert text.startswith(
            "Non-inferiority shown" if ok else "Non-inferiority not shown")
        assert f"{_pp(bound)} percentage points" in text
        assert "-2.00 percentage points" in text


def test_sequential_texts_follow_boundary_and_direction():
    for (llr, diff), text in sequential_texts():
        if llr >= 3.0:
            expected = {None: "Significant difference", 0.01: "Significant gain",
                        -0.01: "Significant loss"}[diff]
            assert text.startswith(expected), text
        elif llr <= -1.6:
            assert text.startswith("Futility reached")
            assert "not ruled out" in text
        else:
            assert text.startswith("Test running")


def test_continuous_texts_follow_significance():
    for (sig, label), text in continuous_texts():
        assert text.startswith("Significant") is sig
        if sig and label:
            assert f"'{label}' has the highest observed mean" in text
        if not sig:
            assert "highest" not in text
            assert "winner" not in text.replace("no winner can be named", "")


@pytest.mark.parametrize("generator", [continuous_monetary_texts, frequentist_monetary_texts])
def test_monetary_texts_never_call_a_range_with_zero_a_result(generator):
    for key, text in generator():
        m, sig = key[0], key[-1]
        if not sig or m["ci_low"] <= 0 <= m["ci_high"]:
            assert ("directional" in text) or ("not statistically significant" in text) \
                or ("does not show" in text), text


def test_one_sided_less_monetary_text_reads_at_least():
    m = {"point_estimate": -366000.0, "ci_low": -INF, "ci_high": -91500.0,
         "projection_period": 183}
    text = frequentist_monetary_conclusion("B", m, True, AlternativeHypothesis.LESS)
    assert "cost at least 91,500" in text
    assert "at most" not in text
    assert "a loss of 366,000" in text


def test_continuous_monetary_loss_is_not_negated_twice():
    text = continuous_monetary_conclusion("B", MONETARY[1], True)
    assert "loss of 5,000" in text and "-5,000 versus" not in text


def test_behavioral_texts_follow_sign_and_quote_p():
    for (sig, lift, p), text in behavioral_texts():
        assert text.startswith("Significant") is sig
        assert fmt_p_value(p) in text
        assert f"{lift:+.2%}" in text
        if sig:
            assert ("higher" in text) is (lift > 0)


def test_interaction_texts_name_the_scale_and_follow_sign():
    for (inter, coef, p, label), text in interaction_texts():
        sig = p < 0.05
        assert "log-odds" in text
        assert f"coefficient {coef:+.3f}" in text
        assert f"{label} = {p:.4f}" in text
        assert "sum of" not in text
        if inter:
            if sig:
                assert text.startswith(
                    "Positive interaction" if coef > 0 else "Negative interaction")
            else:
                assert text.startswith("No significant interaction")
        else:
            assert text.startswith("Significant") is sig
            if sig:
                assert ("raises" in text) is (coef > 0)


def test_srm_texts_follow_the_check():
    for (mismatch, p), text in srm_texts():
        assert ("CRITICAL ALERT" in text) is mismatch
        assert fmt_p_value(p) in text


def test_p_values_never_print_as_zero():
    assert fmt_p_value(1e-12) == "p < 0.0001"
    assert fmt_p_value(0.04996) == "p = 0.0500"
    assert fmt_p_value(float("nan")) == "p undefined"


# --------------------------------------------------------------------- #
#  3. End to end: each engine's conclusion against its own result
# --------------------------------------------------------------------- #

DESIGNS = [
    ([20000, 20000], [600, 600]),          # null
    ([20000, 20000], [600, 720]),          # effect
    ([20000, 5000, 20000], [600, 190, 540]),  # three arms, unequal
]


@pytest.mark.parametrize("visitors, conversions", DESIGNS)
def test_frequentist_engine_conclusions(visitors, conversions):
    results = FrequentistEngine().run_synthesis(
        ExperimentInput(visitors=visitors, conversions=conversions)
    )
    for r in results:
        assert_clean(r.conclusion)
        assert r.conclusion.startswith("Significant") is r.is_significant
        assert f"{_pp(r.ci_diff[0])} to {_pp(r.ci_diff[1])}" in r.conclusion


@pytest.mark.parametrize("visitors, conversions", [([60, 60], [3, 12]), ([40, 50], [8, 9])])
def test_boschloo_engine_conclusions(visitors, conversions):
    for r in BoschlooEngine().run(ExperimentInput(visitors=visitors, conversions=conversions)):
        assert_clean(r.conclusion)
        assert r.conclusion.startswith("Significant") is r.is_significant
        assert f"{_pp(r.ci_diff[0])} to {_pp(r.ci_diff[1])}" in r.conclusion


@pytest.mark.parametrize("visitors, conversions", DESIGNS)
def test_bayesian_engine_conclusions(visitors, conversions):
    engine = BayesianEngine(seed=7)
    results = engine.run_probability_analysis(
        ExperimentInput(visitors=visitors, conversions=conversions), n_samples=20_000
    )
    n = len(visitors) - 1
    for r in results:
        assert_clean(r.conclusion)
        assert r.conclusion.startswith(_band(r.prob_beat_control))
        assert fmt_probability(r.prob_beat_control) in r.conclusion
        assert fmt_probability(r.prob_being_best) in r.conclusion
        assert ("multiplicity" in r.conclusion) is (n > 1)

    labels = [f"V{i}" for i in range(len(visitors))]
    rows = engine.run_monetary_projection(
        visitors, conversions,
        BusinessCaseInput(aovs={lab: 50.0 for lab in labels}, runtime_days=14),
        variant_labels=labels, n_simulations=20_000,
    )
    for row in rows:
        assert_clean(row["conclusion"])
        assert row["conclusion"].startswith(_band(row["prob_beat_control"]))
        assert f"expected gain is {row['expected_uplift']:,.0f}" in row["conclusion"]
        assert f"expected loss is {row['expected_risk']:,.0f}" in row["conclusion"]


def test_srm_engine_conclusions():
    for observed in ([10000, 10050], [10000, 10600]):
        res = SRMEngine.calculate_chi_squared(observed, [0.5, 0.5])
        assert_clean(res.conclusion)
        assert ("CRITICAL ALERT" in res.conclusion) is res.is_mismatch


def test_interaction_engine_conclusions():
    df = pd.DataFrame({
        "t1": list("AABB"), "t2": list("ABAB"),
        "visitors": [25000, 24800, 25100, 24900], "conversions": [750, 810, 830, 960],
    })
    results, _ = InteractionEngine().run_interaction_analysis(df, ["t1", "t2"])
    for r in results:
        assert_clean(r.conclusion)
        if r.conclusion == "Baseline Group":
            continue
        if r.is_interaction:
            assert r.conclusion.startswith(
                "No significant interaction") is (not r.is_significant)
        else:
            assert r.conclusion.startswith("Significant") is r.is_significant


@pytest.mark.parametrize("shift", [0.0, 0.4])
def test_continuous_and_behavioral_engine_conclusions(shift):
    rng = np.random.default_rng(3)
    a = rng.lognormal(3.0, 0.6, 600)
    b = rng.lognormal(3.0 + shift, 0.6, 600)
    df = pd.DataFrame({"variant": ["A"] * 600 + ["B"] * 600, "revenue": np.r_[a, b]})
    result = ContinuousMetricEngine.run_comparison_suite(
        df, ContinuousMetricConfig(
            kpi="revenue", group_col="variant", control_label="A")
    )
    assert_clean(result.conclusion)
    assert result.conclusion.startswith("Significant") is result.is_significant

    beh = BehavioralEngine().run_welch_inference(
        df.rename(columns={"variant": "experience_variant_label"}), "revenue", "A"
    )
    assert_clean(beh["conclusion"])
    assert beh["conclusion"].startswith("Significant") is beh["is_significant"]
