"""
Structured risk flags (roadmap item A1): the enum, the field on every
result, and one triggering and one near-miss input per code. Flags that come
with an existing warning text are also asserted next to that text in
test_continuous.py, test_interaction.py and test_interaction_pairwise.py.
"""

import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foe.bayesian import BayesianEngine
from foe.continuous import ContinuousMetricEngine
from foe.continuous import paths as _paths
from foe.core.models import (
    GATING_FLAGS,
    AnalysisUnit,
    BayesianResult,
    BoschlooResult,
    ContinuousApproach,
    ContinuousMetricConfig,
    ContinuousMetricResult,
    DecisionRiskResult,
    ExperimentInput,
    FrequentistResult,
    RiskFlag,
)
from foe.core.models.flags import flag_codes, ordered_flags
from foe.frequentist import BoschlooEngine, FrequentistEngine, risk
from foe.frequentist.flags import relative_interval_flags
from foe.interaction import InteractionEngine
from foe.interaction import engine as _interaction_engine
from foe.srm import SRMEngine

DOCS_PAGE = Path(__file__).resolve().parents[1] / "docs" / "risk-flags.md"


def synth(visitors, conversions, **kw):
    return FrequentistEngine.run_synthesis(
        ExperimentInput(visitors=visitors, conversions=conversions, **kw)
    )[0]


# --------------------------------------------------------------------- #
#  The enum and the field
# --------------------------------------------------------------------- #

def test_gating_set_matches_severity():
    assert GATING_FLAGS == {RiskFlag.SRM_DETECTED, RiskFlag.TRIGGER_IMBALANCE,
                            RiskFlag.COVARIATE_IMBALANCE, RiskFlag.COVARIATE_LEAKAGE_SUSPECTED,
                            RiskFlag.BLANK_OUTCOME_IMBALANCE}
    assert all(f.is_gating == (f in GATING_FLAGS) for f in RiskFlag)


def test_codes_are_unique_snake_case_strings():
    codes = [f.value for f in RiskFlag]
    assert len(codes) == len(set(codes))
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", c) for c in codes)
    assert RiskFlag.SEPARATION == "separation"


def test_ordered_flags_dedups_in_declaration_order():
    flags = [RiskFlag.SEPARATION, RiskFlag.SRM_DETECTED, RiskFlag.SEPARATION]
    assert ordered_flags(flags) == [RiskFlag.SRM_DETECTED, RiskFlag.SEPARATION]
    assert flag_codes(flags) == ["srm_detected", "separation"]


def test_model_field_validates_into_declaration_order():
    r = synth([50, 50], [50, 50])
    assert r.model_dump(mode="json")["risk_flags"] == [
        "insufficient_variance", "sparse_conversions",
    ]
    raw = r.model_dump()
    raw["risk_flags"] = list(reversed(raw["risk_flags"])) * 2
    assert FrequentistResult.model_validate(raw).risk_flags == r.risk_flags


def test_flags_round_trip_json():
    # A bounded case: infinite interval bounds do not round-trip yet (A3).
    r = synth([1000, 1000], [4, 20])
    assert r.risk_flags == [RiskFlag.SPARSE_CONVERSIONS]
    assert FrequentistResult.model_validate_json(r.model_dump_json()) == r
    d = risk.assess_risk(0.04, alpha=0.05, power=0.8, prior=0.1)
    assert DecisionRiskResult.model_validate_json(d.model_dump_json()) == d


@pytest.mark.parametrize(
    "model", [FrequentistResult, BoschlooResult, BayesianResult,
              ContinuousMetricResult, DecisionRiskResult],
)
def test_every_model_result_has_the_field_defaulting_empty(model):
    field = model.model_fields["risk_flags"]
    assert field.default_factory() == []


def test_docs_page_lists_exactly_the_codes_with_their_severity():
    rows = re.findall(r"^\| `([a-z_]+)` \| (gating|diagnostic) \|",
                      DOCS_PAGE.read_text("utf-8"), re.M)
    assert [c for c, _ in rows] == [f.value for f in RiskFlag]
    assert {c for c, s in rows if s == "gating"} == {f.value for f in GATING_FLAGS}


# --------------------------------------------------------------------- #
#  Frequentist results
# --------------------------------------------------------------------- #

def test_clean_comparison_has_no_flags():
    assert synth([10_000, 10_000], [300, 345]).risk_flags == []


@pytest.mark.parametrize(
    "visitors, conversions, sparse",
    [
        ([1000, 1000], [4, 20], True),    # 4 conversions in control
        ([1000, 1000], [5, 20], False),   # 5: not sparse
        ([100, 100], [96, 90], True),     # 4 non-conversions in control
        ([100, 100], [95, 90], False),
    ],
)
def test_sparse_conversions_threshold(visitors, conversions, sparse):
    r = synth(visitors, conversions)
    assert (RiskFlag.SPARSE_CONVERSIONS in r.risk_flags) is sparse


def test_degenerate_arms_flag_insufficient_variance_next_to_the_warning():
    r = synth([50, 50], [50, 50])
    assert r.warning is not None and r.warning.startswith("Both arms converted")
    assert RiskFlag.INSUFFICIENT_VARIANCE in r.risk_flags
    assert synth([50, 50], [49, 50]).warning is None


def test_relative_interval_flags():
    # run_synthesis's score interval (C1.10) is defined and bounded whenever the control has
    # a conversion, so neither flag is raised there; Fieller (Lin) and MOVER (Boschloo) still
    # raise them, through the same helper.
    for visitors, conversions in (([1000, 1000], [20, 0]), ([200, 200], [1, 4])):
        r = synth(visitors, conversions)
        assert r.ci_relative is not None
        assert not {RiskFlag.RELATIVE_INTERVAL_UNDEFINED,
            RiskFlag.RELATIVE_INTERVAL_UNBOUNDED} & set(r.risk_flags)
    assert relative_interval_flags(0.5, None) == [RiskFlag.RELATIVE_INTERVAL_UNDEFINED]
    assert relative_interval_flags(
        0.5, (-math.inf, math.inf)) == [RiskFlag.RELATIVE_INTERVAL_UNBOUNDED]
    # Control rate 0: no relative lift at all, so no relative-interval flag.
    no_lift = synth([1000, 1000], [0, 5])
    assert no_lift.uplift is None
    assert not {RiskFlag.RELATIVE_INTERVAL_UNDEFINED,
        RiskFlag.RELATIVE_INTERVAL_UNBOUNDED} & set(no_lift.risk_flags)


def test_one_sided_interval_is_not_unbounded():
    r = synth([10_000, 10_000], [300, 345], alternative="greater")
    assert r.ci_relative[1] == float("inf")
    assert r.risk_flags == []


def test_boschloo_relative_interval_defined_and_never_sparse():
    # The exact interval is defined with no challenger conversions (lower
    # limit -100%), so relative_interval_undefined does not occur here.
    (r,) = BoschlooEngine().run(ExperimentInput(visitors=[20, 20], conversions=[3, 0]))
    assert r.risk_flags == []
    assert r.ci_relative[0] == -1.0
    (ok,) = BoschlooEngine().run(ExperimentInput(visitors=[20, 20], conversions=[3, 2]))
    assert ok.risk_flags == []


def lin_frame(seed=0, n=400):
    rng = np.random.default_rng(seed)
    pre = rng.normal(10, 2, 2 * n)
    variant = np.repeat(["control", "treat"], n)
    y = pre + rng.normal(0, 1, 2 * n) + np.where(variant == "treat", 0.5, 0.0)
    return pd.DataFrame({"y": y, "pre": pre, "variant": variant})


def test_lin_flags_inferred_control():
    df = lin_frame()
    (inferred,) = FrequentistEngine.run_lin_adjustment(df, "y", "pre", "variant")
    assert inferred.risk_flags == ["control_inferred"]
    (given,) = FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", "variant", control_label="control"
    )
    assert given.risk_flags == []


def test_high_false_positive_risk():
    weak = risk.assess_risk(0.04, alpha=0.05, power=0.8, prior=0.1)
    assert weak.fpr_at_p > 0.20 and weak.risk_flags == [
        RiskFlag.HIGH_FALSE_POSITIVE_RISK]
    strong = risk.assess_risk(1e-6, alpha=0.05, power=0.8, prior=0.1)
    assert strong.fpr_at_p < 0.20 and strong.risk_flags == []
    not_sig = risk.assess_risk(0.5)
    assert not_sig.fpr_at_p is None and not_sig.risk_flags == []


def test_bayesian_result_carries_an_empty_list():
    results = BayesianEngine().run_probability_analysis(
        ExperimentInput(visitors=[1000, 1000], conversions=[50, 60])
    )
    assert all(r.risk_flags == [] for r in results)


# --------------------------------------------------------------------- #
#  SRM
# --------------------------------------------------------------------- #

def test_srm_detected_is_gating():
    bad = SRMEngine.calculate_chi_squared([5000, 5600], [0.5, 0.5])
    assert bad.is_mismatch and bad.risk_flags == ["srm_detected"]
    assert RiskFlag(bad.risk_flags[0]).is_gating
    ok = SRMEngine.calculate_chi_squared([5000, 5010], [0.5, 0.5])
    assert ok.risk_flags == []
    assert SRMEngine.calculate_chi_squared([0, 0], [0.5, 0.5]).risk_flags == []


def test_segment_srm_is_diagnostic_per_row():
    df = pd.DataFrame({
        "variant": ["A"] * 1000 + ["B"] * 1000,
        "device": ["mobile"] * 300 + ["desktop"] * 700 + ["mobile"] * 700 + ["desktop"] * 300,
    })
    report = SRMEngine().diagnose_segments(df, ["device"], "variant", [0.5, 0.5])
    assert all(row.risk_flags == ["segment_srm_detected"] for row in report)
    balanced = df.assign(device="all")
    (row,) = SRMEngine().diagnose_segments(balanced, ["device"], "variant", [0.5, 0.5])
    assert row.risk_flags == []


# --------------------------------------------------------------------- #
#  Interaction
# --------------------------------------------------------------------- #

def two_tests():
    return pd.DataFrame({
        "t1": ["A", "B", "A", "B"], "t2": ["A", "A", "B", "B"],
        "visitors": [25_000, 24_800, 25_100, 24_900],
        "conversions": [900, 810, 830, 960],
    })


def test_not_converged_is_set_on_every_term(monkeypatch):
    real = _interaction_engine.binomial_glm

    def stalled(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), converged=False)

    monkeypatch.setattr(_interaction_engine, "binomial_glm", stalled)
    results, warnings = InteractionEngine(
    ).run_interaction_analysis(two_tests(), ["t1", "t2"])
    assert any("did not converge" in w for w in warnings)
    assert all(r.risk_flags == ["not_converged"] for r in results)


def test_screen_without_correction_has_no_flags():
    results, warnings = InteractionEngine(
    ).screen_pairwise_interactions(two_tests(), ["t1", "t2"])
    assert warnings == [] and all(r.risk_flags == [] for r in results)


# --------------------------------------------------------------------- #
#  Continuous metrics: the failure paths without an existing test
# --------------------------------------------------------------------- #

GROUP_COL = "experience_variant_label"


def gamma_frame(groups=3, seed=0, n=300):
    rng = np.random.default_rng(seed)
    labels = ["Control", "B", "C"][:groups]
    return pd.DataFrame({
        GROUP_COL: np.repeat(labels, n),
        "revenue": np.concatenate([rng.gamma(2.0, 25.0 + 10 * i, n) for i in range(groups)]),
    })


def run(df, **kw):
    return ContinuousMetricEngine().run_comparison_suite(
        df, ContinuousMetricConfig(kpi="revenue", **kw)
    )


def test_gamma_means_test_failure_is_primary(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("forced")

    monkeypatch.setattr(_paths, "gamma_means_test", broken)
    r = run(gamma_frame(groups=2), approach=ContinuousApproach.GAMMA_GLM)
    assert r.p_value == 1.0
    assert RiskFlag.PRIMARY_TEST_FAILED in r.risk_flags


def test_distribution_test_failure_is_secondary(monkeypatch):
    monkeypatch.setattr(_paths, "fit_unit_model", lambda *a, **k: (float("nan"), 2))
    r = run(gamma_frame(groups=2), approach=ContinuousApproach.GAMMA_GLM)
    assert any("distribution test was not computed" in w for w in r.warnings)
    assert RiskFlag.SECONDARY_TEST_FAILED in r.risk_flags
    assert RiskFlag.PRIMARY_TEST_FAILED not in r.risk_flags


def test_posthoc_failure_is_secondary(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("forced")

    monkeypatch.setattr(_paths, "games_howell", broken)
    monkeypatch.setattr(_paths, "tukey_hsd", broken)
    r = run(gamma_frame(groups=3))
    assert r.is_significant
    assert any("post-hoc could not be computed" in w for w in r.warnings)
    assert RiskFlag.SECONDARY_TEST_FAILED in r.risk_flags


def test_zero_row_notices_stay_text_only():
    df = gamma_frame(groups=2)
    df.loc[:9, "revenue"] = 0.0
    per_txn = run(df, unit=AnalysisUnit.PER_TRANSACTION)
    assert any("excluded 10 zero-value" in w for w in per_txn.warnings)
    no_zeros = run(gamma_frame(groups=2), unit=AnalysisUnit.PER_VISITOR)
    assert any("No zero-value rows found" in w for w in no_zeros.warnings)
    assert per_txn.risk_flags == [RiskFlag.ORDERS_NOT_CLUSTERED]
    assert no_zeros.risk_flags == []
