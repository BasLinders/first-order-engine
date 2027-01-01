"""
analyze() facade (roadmap A4b; docs/dev/design/analyze-facade.md, sections 4 and 8).

Every comparison must equal a direct engine call on the same input: the facade adds no
statistics.
"""

import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from foe import analyze
from foe.analysis import (
    AnalysisResult,
    BayesianOptions,
    ExactOptions,
    FixedOptions,
    GroupSequentialOptions,
    SequentialOptions,
)
from foe.bayesian import BayesianEngine, History, LiftPrior
from foe.core.input_hash import arm_counts_hash
from foe.core.models import (
    AlternativeHypothesis,
    ExperimentInput,
    GroupSequentialTrajectory,
    RiskFlag,
    SequentialDataPoint,
    SequentialTrajectory,
)
from foe.frequentist import BoschlooEngine, FrequentistEngine
from foe.schemas import from_json, to_json
from foe.sequential import GSDEngine, SequentialEngine
from foe.sequential import TestType as SequentialTestType
from foe.srm import SRMEngine

VARIANTS = ["control", "b", "c"]
VISITORS = [10_000, 10_050, 9_980]
CONVERSIONS = [500, 560, 512]
DAY0 = dt.date(2026, 1, 1)


def _looks(visitors=VISITORS, conversions=CONVERSIONS, variants=VARIANTS, days=4):
    """Cumulative counts growing linearly to the totals over ``days`` dates."""
    out = []
    for k in range(days):
        share = (k + 1) / days
        for label, n, x in zip(variants, visitors, conversions):
            out.append(SequentialDataPoint(
                date=DAY0 + dt.timedelta(days=k),
                variant_name=label,
                visitors=round(n * share),
                conversions=round(x * share),
            ))
    return out


def _frame(looks):
    return pd.DataFrame({
        "measurement_date": [p.date for p in looks],
        "variant_name": [p.variant_name for p in looks],
        "visitors": [p.visitors for p in looks],
        "conversions": [p.conversions for p in looks],
    })


def _round_trip(result: AnalysisResult) -> None:
    assert from_json("AnalysisResult", to_json(result)) == result
    assert AnalysisResult.model_validate_json(result.model_dump_json()) == result


# --------------------------------------------------------------------- #
#  Each method equals a direct engine call
# --------------------------------------------------------------------- #

def test_fixed_equals_run_synthesis():
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, alpha=0.1,
                     options=FixedOptions(alternative="greater", reduction_factor=1.2))
    direct = FrequentistEngine.run_synthesis(ExperimentInput(
        visitors=VISITORS, conversions=CONVERSIONS, labels=VARIANTS,
        confidence_level=0.9, alternative=AlternativeHypothesis.GREATER,
        reduction_factor=1.2,
    ))
    assert result.method == "fixed"
    assert result.comparisons == direct
    assert result.analysis_settings.alpha == pytest.approx(0.1)
    assert result.analysis_settings.input_hash == direct[0].analysis_settings.input_hash
    _round_trip(result)


def test_exact_equals_boschloo():
    variants, visitors, conversions = ["a", "b"], [40, 40], [3, 11]
    result = analyze(variants, visitors, conversions, method="exact",
                     options=ExactOptions(sampling_points=16))
    direct = BoschlooEngine(sampling_points=16).run(ExperimentInput(
        visitors=visitors, conversions=conversions, labels=variants,
    ))
    assert result.comparisons == direct
    _round_trip(result)


def test_bayesian_equals_engine_with_the_c115_priors():
    history = History(conversions=4_800, visitors=100_000, weight=0.05)
    lift = LiftPrior(mean_log_lift=0.0, std_log_lift=0.2)
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="bayesian",
                     options=BayesianOptions(lift_prior=lift, history=history,
                                             n_samples=20_000, seed=7))
    direct = BayesianEngine().run_probability_analysis(
        ExperimentInput(visitors=VISITORS, conversions=CONVERSIONS, labels=VARIANTS),
        lift_prior=lift, n_samples=20_000, seed=7, history=history,
    )
    assert result.comparisons == direct
    settings = result.analysis_settings
    assert settings.seed == 7 and settings.history.weight == 0.05
    assert settings.alpha is None
    _round_trip(result)


def test_bayesian_default_lift_prior_and_echoed_seed():
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="bayesian",
                     options={"n_samples": 10_000})
    settings = result.analysis_settings
    assert (settings.lift_prior.mean_log_lift,
            settings.lift_prior.std_log_lift) == (0.0, 1.0)
    again = analyze(VARIANTS, VISITORS, CONVERSIONS, method="bayesian",
                    options={"n_samples": 10_000, "seed": settings.seed})
    assert again.comparisons == result.comparisons


def test_sequential_equals_engine():
    looks = _looks()
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="sequential", looks=looks,
                     look_id="look-4",
                     options=SequentialOptions(tau=0.0001, max_visitors=50_000))
    direct = SequentialEngine().process_test_trajectory(
        _frame(looks), SequentialTestType.MULTI_SAMPLE, tau=0.0001, alpha=0.05, beta=0.2,
        num_variants=2, max_visitors=50_000, control_group_name="control",
        look_id="look-4",
    )
    assert result.comparisons == direct
    assert all(isinstance(c, SequentialTrajectory) for c in result.comparisons)
    assert result.analysis_settings.input_hash == direct[0].analysis_settings.input_hash
    assert result.analysis_settings.look_id == "look-4"
    _round_trip(result)


def test_group_sequential_equals_engine():
    looks = _looks()
    options = GroupSequentialOptions(max_visitors=40_000, spending_function="pocock",
                                     alternative="greater")
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="group_sequential",
                     looks=looks, options=options)
    direct = GSDEngine().process_test_trajectory(
        _frame(looks), SequentialTestType.MULTI_SAMPLE, alpha=0.05, max_visitors=40_000,
        spending_method="pocock", control_group_name="control",
        alternative=AlternativeHypothesis.GREATER,
    )
    assert result.comparisons == direct
    assert all(isinstance(c, GroupSequentialTrajectory) for c in result.comparisons)
    _round_trip(result)


def test_trajectories_follow_arm_order_not_first_appearance():
    # Challenger c appears before b in the looks.
    looks = sorted(_looks(), key=lambda p: (p.date, p.variant_name != "c"))
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="sequential", looks=looks,
                     options={"tau": 0.0001})
    assert [c.variant_name for c in result.comparisons] == ["b", "c"]


# --------------------------------------------------------------------- #
#  SRM, flags, settings
# --------------------------------------------------------------------- #

def test_srm_always_runs_and_gates():
    result = analyze(["a", "b"], [10_000, 10_600], [500, 520])
    assert result.srm == SRMEngine.calculate_chi_squared(
        [10_000, 10_600], [1.0, 1.0], 0.01)
    assert result.srm.is_mismatch
    assert result.risk_flags[0] == RiskFlag.SRM_DETECTED
    assert len(result.comparisons) == 1  # the analysis still runs


def test_expected_split_reaches_the_srm_check_and_the_echo():
    result = analyze(["a", "b"], [10_000, 20_000], [500, 1_000], expected_split=[1, 2])
    assert not result.srm.is_mismatch
    assert result.analysis_settings.expected_ratio == [1.0, 2.0]
    assert result.analysis_settings.srm_alpha == 0.01
    assert result.srm.analysis_settings.expected_ratio == [1.0, 2.0]


def test_risk_flags_are_the_deduplicated_union():
    # Sparse arms in both comparisons, a look_id on a fixed test, and an SRM.
    result = analyze(VARIANTS, [400, 300, 300], [2, 3, 1], look_id="L2")
    parts = list(result.srm.risk_flags)
    for c in result.comparisons:
        parts += c.risk_flags
    assert set(result.risk_flags) == set(parts)
    assert len(result.risk_flags) == len(set(result.risk_flags))
    assert RiskFlag.SPARSE_CONVERSIONS in result.risk_flags
    assert RiskFlag.FIXED_HORIZON_PEEKING in result.risk_flags
    assert RiskFlag.SRM_DETECTED in result.risk_flags


def test_input_hash_is_the_arm_counts_hash():
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="bayesian",
                     options={"n_samples": 5_000, "seed": 1})
    assert result.analysis_settings.input_hash == arm_counts_hash(VISITORS, CONVERSIONS)


def test_arms_and_placeholders():
    result = analyze(VARIANTS, VISITORS, CONVERSIONS)
    assert [a.label for a in result.arms] == VARIANTS
    assert result.arms[1].rate == pytest.approx(560 / 10_050)
    assert result.guardrails == [] and result.secondary == []
    assert result.recommendation is None
    assert result.schema_version == "1"


# --------------------------------------------------------------------- #
#  to_arrays
# --------------------------------------------------------------------- #

def test_to_arrays_fixed():
    arrays = analyze(VARIANTS, VISITORS, CONVERSIONS).to_arrays()
    assert {"p_value", "uplift", "is_significant", "ci_diff_lower", "ci_diff_upper",
            "ci_relative_lower", "ci_relative_upper"} <= set(arrays)
    assert "conclusion" not in arrays and "ci_diff" not in arrays
    assert all(a.shape == (2,) and a.dtype == float for a in arrays.values())


def test_to_arrays_missing_values_are_nan():
    # A control with no conversions: uplift and ci_relative are None.
    arrays = analyze(["a", "b"], [1_000, 1_000], [0, 4]).to_arrays()
    assert math.isnan(arrays["uplift"][0])
    assert math.isnan(arrays["ci_relative_lower"][0])


def test_to_arrays_trajectories_use_the_final_look():
    result = analyze(VARIANTS, VISITORS, CONVERSIONS, method="group_sequential",
                     looks=_looks(), options={"max_visitors": 40_000})
    arrays = result.to_arrays()
    assert arrays["visitors"].tolist() == [10_050, 9_980]
    assert arrays["z_score"][0] == result.comparisons[0].final.z_score
    assert "status" not in arrays and "measurement_date" not in arrays


# --------------------------------------------------------------------- #
#  Errors
# --------------------------------------------------------------------- #

def test_options_of_another_method_raise():
    with pytest.raises(ValueError, match="takes FixedOptions"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, options=BayesianOptions())


@pytest.mark.parametrize("method,field", [("sequential", "tau"),
                                          ("group_sequential", "max_visitors")])
def test_sequential_methods_need_their_required_option(method, field):
    with pytest.raises(ValueError, match=field):
        analyze(VARIANTS, VISITORS, CONVERSIONS, method=method, looks=_looks())


def test_alpha_with_the_bayesian_method_raises():
    with pytest.raises(ValueError, match="no significance level"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, method="bayesian", alpha=0.05)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_alpha_out_of_range_raises(alpha):
    with pytest.raises(ValueError, match="alpha"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, alpha=alpha)


def test_looks_are_checked():
    seq = {"method": "sequential", "options": {"tau": 0.0001}}
    with pytest.raises(ValueError, match="needs looks"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, **seq)
    with pytest.raises(ValueError, match="takes no looks"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, looks=_looks())
    with pytest.raises(ValueError, match="differs from its counts"):
        analyze(VARIANTS, [10_000, 10_050, 9_981], CONVERSIONS, looks=_looks(), **seq)
    with pytest.raises(ValueError, match="no rows for variant 'c'"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, **seq,
                looks=[p for p in _looks() if p.variant_name != "c"])
    with pytest.raises(ValueError, match="not in variants"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, **seq,
                looks=_looks() + [SequentialDataPoint(date=DAY0, variant_name="d",
                                                      visitors=1, conversions=0)])
    with pytest.raises(ValueError, match="two rows"):
        analyze(VARIANTS, VISITORS, CONVERSIONS, **seq, looks=_looks() + _looks()[:1])


def test_labels_and_split_are_checked():
    with pytest.raises(ValueError, match="unique"):
        analyze(["a", "a"], [100, 100], [5, 6])
    with pytest.raises(ValueError, match="labels for"):
        analyze(["a", "b"], [100, 100, 100], [5, 6, 7])
    with pytest.raises(ValueError, match="expected_split"):
        analyze(["a", "b"], [100, 100], [5, 6], expected_split=[1])
    with pytest.raises(ValueError):
        analyze(["a", "b"], [100, 100], [5, 200])  # ExperimentInput's own check


def test_comparisons_must_match_the_method():
    raw = json.loads(analyze(VARIANTS, VISITORS, CONVERSIONS).model_dump_json())
    raw["method"] = "bayesian"
    with pytest.raises(ValueError):
        AnalysisResult.model_validate_json(json.dumps(raw))


# --------------------------------------------------------------------- #
#  Package
# --------------------------------------------------------------------- #

def test_import_foe_loads_no_engine():
    code = (
        "import sys, foe; "
        "assert 'pandas' not in sys.modules and 'scipy' not in sys.modules; "
        "assert callable(foe.analyze); print('ok')"
    )
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, cwd=root)
    assert out.returncode == 0, out.stderr
