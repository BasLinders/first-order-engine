"""
Public API contract.

FOE's package-level imports are its public API: consumers (notably the consumer
app in docs/dev/module-split.md) import from ``foe.<package>``, never from the
modules inside it. This test pins that surface so a restructure that drops or
renames a public name fails here, not in a consumer after it bumps its FOE pin.

When a public name is added, add it to ``__all__`` and to the list below.
Removing one is a breaking change.
"""

import importlib

import pytest

# Package -> names that must be importable from it. Includes everything
# the consumer app uses; see docs/dev/module-split.md "The consumer's FOE surface".
PUBLIC_API = {
    "foe": ["analyze"],
    "foe.analysis": [
        "aa_check",
        "AACheck",
        "AAMetricRow",
        "AAPeriod",
        "AAStatus",
        "AATest",
        "ResampledRate",
        "ResampleUnit",
        "AnalysisMethod",
        "AnalysisPlan",
        "AnalysisResult",
        "AnalysisValidation",
        "check_unit_counts",
        "check_units",
        "ArmUnits",
        "BlankOutcomeTest",
        "BlankOutcomes",
        "UnitCheck",
        "VariantsSeen",
        "ArmSummary",
        "BayesianOptions",
        "Evidence",
        "EvidenceKind",
        "ExactOptions",
        "FixedOptions",
        "GroupSequentialOptions",
        "PlanCheck",
        "PlanDeviation",
        "PlannedCheck",
        "Recommendation",
        "RecommendedAction",
        "SensitivityCheck",
        "SequentialOptions",
        "VariantRecommendation",
        "Verdict",
        "VerdictKind",
        "analyze",
        "plan_hash",
        "recommend",
    ],
    "foe.core.models": [
        "AACheck",
        "AAMetricRow",
        "AAPeriod",
        "AAStatus",
        "AATest",
        "ResampledRate",
        "ResampleUnit",
        "AlternativeHypothesis",
        "AnalysisMethod",
        "AnalysisResult",
        "AnalysisSettings",
        "AnalysisValidation",
        "ArmUnits",
        "BlankOutcomeTest",
        "BlankOutcomes",
        "UnitCheck",
        "VariantsSeen",
        "ArmSummary",
        "BayesianOptions",
        "ExactOptions",
        "FixedOptions",
        "GroupSequentialOptions",
        "SequentialOptions",
        "Evidence",
        "EvidenceKind",
        "Recommendation",
        "RecommendedAction",
        "VariantRecommendation",
        "SensitivityCheck",
        "Verdict",
        "VerdictKind",
        "AnalysisPlan",
        "PlanCheck",
        "PlanDeviation",
        "PlannedCheck",
        "AnalysisUnit",
        "BaselineExtractionParams",
        "BetaPriorSettings",
        "BinomialExtractionParams",
        "BQConnectionConfig",
        "BusinessCaseInput",
        "ContinuousApproach",
        "ContinuousExtractionParams",
        "ContinuousMetricConfig",
        "Correction",
        "DateRange",
        "ExperimentDefinition",
        "ExperimentInput",
        "GATING_FLAGS",
        "InteractionExtractionParams",
        "InteractionScreenTerm",
        "InteractionTerm",
        "LiftPriorSettings",
        "HistorySettings",
        "LinAdjustmentRow",
        "MLAdjustmentRow",
        "ArmValues",
        "MeanSums",
        "MeanTestResult",
        "RouteReason",
        "RiskFlag",
        "SCHEMA_VERSION",
        "SrmCheck",
        "SrmSegmentRow",
        "SequentialExtractionParams",
        "UnitExtractionParams",
        "VarianceScaling",
        "MetricKind",
        "GroupSequentialMeanLook",
        "GroupSequentialMeanTrajectory",
        "SequentialMeanLook",
        "SequentialMeanTrajectory",
    ],
    "foe.data.sql.experiments": [
        "build_autodetect_event_names_query",
        "build_autodetect_kpi_query",
        "build_autodetect_variants_query",
        "build_baseline",
        "build_binomial",
        "build_binomial_from_shared_scan",
        "build_continuous",
        "build_continuous_from_shared_scan",
        "build_interaction",
        "build_sequential",
        "build_variants_seen",
        "build_shared_scan_select",
    ],
    "foe.continuous": [
        "ContinuousMetricEngine",
        "NegBinFitResult",
    ],
    "foe.frequentist": [
        "BoschlooEngine",
        "FrequentistEngine",
        "apply_dunnett",
        "apply_sidak",
        "compute_mover_relative_interval",
        "compute_non_inferiority",
        "compute_relative_interval",
        "risk",
    ],
    "foe.frequentist.risk": [
        "DEFAULT_PRIOR",
        "DEFAULT_SENSITIVITY_MODE",
        "PRIOR_PRESETS",
        "assess_risk",
        "false_negative_discovery_rate",
        "false_positive_risk",
        "fpr_at_p_value",
        "resolve_prior",
    ],
    "foe.pretest": [
        "PretestEngine",
        "TrafficForecastingEngine",
    ],
    "foe.bayesian": [
        "BayesianEngine",
        "DEFAULT_LIFT_PRIOR",
        "History",
        "LiftPrior",
        "MixtureLiftPrior",
        "estimate_lift_prior",
        "get_lift_prior",
        "mc_margin",
        "prior_prob_positive_lift",
    ],
    "foe.sequential": [
        "SequentialEngine",
        "TestType",
    ],
    "foe.srm": ["SRMEngine"],
    "foe.schemas": [
        "FoeJsonSchema",
        "NON_FINITE_STRINGS",
        "all_schemas",
        "from_json",
        "names",
        "schema",
        "to_json",
    ],
    "foe.interaction": ["InteractionEngine"],
    "foe.behavioral": ["BehavioralEngine"],
    "foe.forecasting": ["ForecastingEngine"],
    "foe.hypothesis": ["test_mean", "test_paired_means", "test_paired_rates", "test_rate"],
    "foe.viz": ["VizEngine"],
    "foe.data": ["DataEngine"],
}

# (package, class) -> methods that must exist on it. The consumer app calls
# these on the class or an instance; see docs/dev/module-split.md "The consumer's FOE
# surface".
ENGINE_METHODS = {
    ("foe.continuous", "ContinuousMetricEngine"): [
        "detect_outliers",
        "fit_gamma",
        "fit_negbin",
        "generate_monetary_conclusion",
        "is_count_kpi",
        "run_business_case",
        "run_comparison_suite",
        "winsorize_series",
    ],
    ("foe.frequentist", "FrequentistEngine"): [
        "calculate_aggregate_variance_factor",
        "estimate_monetary_impact_per_variant",
        "generate_monetary_conclusion",
        "run_synthesis",
    ],
    ("foe.pretest", "PretestEngine"): [
        "calculate_fixed_sample_size",
        "calculate_fixed_sample_size_continuous",
        "calculate_mde_from_forecast",
        "calculate_mde_table",
        "calculate_mde_table_continuous",
        "calculate_power_binomial",
        "calculate_power_continuous",
        "calculate_tail_sample_size",
        "compound_per_visitor_moments",
        "get_z_alpha",
        "per_visitor_moments",
        "relative_mde",
        "sample_skewness",
        "skewness_growth_ratio",
    ],
}


@pytest.mark.parametrize(
    "package,name",
    [(pkg, name) for pkg, names in PUBLIC_API.items() for name in names],
)
def test_public_name_importable(package, name):
    module = importlib.import_module(package)
    assert hasattr(module, name), f"{package}.{name} is missing"


@pytest.mark.parametrize("package", sorted(PUBLIC_API))
def test_public_names_listed_in_all(package):
    module = importlib.import_module(package)
    exported = set(getattr(module, "__all__", ()))
    missing = set(PUBLIC_API[package]) - exported
    assert not missing, f"{package}.__all__ lacks {sorted(missing)}"


@pytest.mark.parametrize("package", sorted(PUBLIC_API))
def test_all_entries_resolve(package):
    module = importlib.import_module(package)
    broken = [n for n in getattr(module, "__all__", ()) if not hasattr(module, n)]
    assert not broken, f"{package}.__all__ names that do not exist: {broken}"


@pytest.mark.parametrize(
    "package,cls_name,method",
    [(pkg, cls, m) for (pkg, cls), methods in ENGINE_METHODS.items() for m in methods],
)
def test_engine_method_callable(package, cls_name, method):
    cls = getattr(importlib.import_module(package), cls_name)
    assert callable(getattr(cls, method, None)), f"{cls_name}.{method} is missing"
