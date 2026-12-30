"""
Structured risk flags (roadmap item A1).

A ``RiskFlag`` is a stable, machine-readable code for a condition that changes
how a result should be read. Every experiment result carries a
``risk_flags`` list: model results as a field of ``RiskFlag`` values, dict
results as a ``"risk_flags"`` key of plain code strings. The existing
free-text warnings stay for people; the codes are for programs.

Each code has one fixed severity:

- gating: the data cannot support a conclusion until the problem is explained;
- diagnostic: the result stands, but its reading changes.

Codes and severities change only in a major version. A code is added together
with the check that sets it. ``docs/risk-flags.md`` documents every code.
"""

from enum import Enum
from typing import Annotated, Iterable, List

from pydantic import AfterValidator, Field


class RiskFlag(str, Enum):
    """Machine-readable risk codes. The value is the code that JSON carries."""

    # Gating.
    SRM_DETECTED = "srm_detected"
    TRIGGER_IMBALANCE = "trigger_imbalance"
    BLANK_OUTCOME_IMBALANCE = "blank_outcome_imbalance"
    COVARIATE_IMBALANCE = "covariate_imbalance"
    COVARIATE_LEAKAGE_SUSPECTED = "covariate_leakage_suspected"

    # Diagnostic: frequentist and exact tests.
    INSUFFICIENT_VARIANCE = "insufficient_variance"
    SPARSE_CONVERSIONS = "sparse_conversions"
    RELATIVE_INTERVAL_UNDEFINED = "relative_interval_undefined"
    RELATIVE_INTERVAL_UNBOUNDED = "relative_interval_unbounded"
    CONTROL_INFERRED = "control_inferred"
    HIGH_FALSE_POSITIVE_RISK = "high_false_positive_risk"
    FIXED_HORIZON_PEEKING = "fixed_horizon_peeking"

    # Diagnostic: SRM by segment.
    SEGMENT_SRM_DETECTED = "segment_srm_detected"

    # Diagnostic: continuous metrics.
    PRIMARY_TEST_FAILED = "primary_test_failed"
    SECONDARY_TEST_FAILED = "secondary_test_failed"
    RANK_TEST_FALLBACK = "rank_test_fallback"
    POOR_DISTRIBUTION_FIT = "poor_distribution_fit"
    POSTHOC_NOT_RUN = "posthoc_not_run"
    ORDERS_NOT_CLUSTERED = "orders_not_clustered"

    # Diagnostic: interaction models.
    SEPARATION = "separation"
    NOT_CONVERGED = "not_converged"
    TERM_NOT_ESTIMABLE = "term_not_estimable"
    CONTINUITY_CORRECTION_APPLIED = "continuity_correction_applied"

    # Diagnostic: sensitivity checks of analyze().
    METHODS_DISAGREE = "methods_disagree"

    # Diagnostic: analyze() checked against an analysis plan.
    METRIC_ADDED_POST_HOC = "metric_added_post_hoc"
    METHOD_CHANGED = "method_changed"
    ALPHA_CHANGED = "alpha_changed"
    OPTIONS_CHANGED = "options_changed"
    ARMS_CHANGED = "arms_changed"
    STOPPED_BEFORE_PLAN = "stopped_before_plan"

    # Diagnostic: guardrail metrics of analyze().
    GUARDRAIL_INCONCLUSIVE = "guardrail_inconclusive"

    # Diagnostic: non-compliance (analyze(exposure=...)).
    WEAK_INSTRUMENT = "weak_instrument"

    # Diagnostic: triggered analysis (analyze(dilution=...)).
    TRIGGER_COMPLEMENT_EFFECT = "trigger_complement_effect"

    # Diagnostic: regression adjustment (run_lin_adjustment).
    MANY_COVARIATES = "many_covariates"

    # Diagnostic: unit-level integrity (check_units).
    CROSS_ARM_UNITS = "cross_arm_units"
    DUPLICATE_UNITS = "duplicate_units"
    BLANK_UNIT_IDS = "blank_unit_ids"

    # Diagnostic: resampling (aa_check).
    RESAMPLED_RATE_ABOVE_ALPHA = "resampled_rate_above_alpha"

    # Diagnostic: Bayesian Monte Carlo.
    LOW_EFFECTIVE_SAMPLE_SIZE = "low_effective_sample_size"

    @property
    def is_gating(self) -> bool:
        """True for gating codes: resolve them before reading the result."""
        return self in GATING_FLAGS


GATING_FLAGS = frozenset({
    RiskFlag.SRM_DETECTED,
    RiskFlag.TRIGGER_IMBALANCE,
    RiskFlag.BLANK_OUTCOME_IMBALANCE,
    RiskFlag.COVARIATE_IMBALANCE,
    RiskFlag.COVARIATE_LEAKAGE_SUSPECTED,
})

_ORDER = {flag: i for i, flag in enumerate(RiskFlag)}


def ordered_flags(flags: Iterable[RiskFlag]) -> List[RiskFlag]:
    """Deduplicates ``flags`` and sorts them in declaration order."""
    return sorted(set(flags), key=_ORDER.__getitem__)


def flag_codes(flags: Iterable[RiskFlag]) -> List[str]:
    """``ordered_flags`` as plain code strings, for dict results."""
    return [f.value for f in ordered_flags(flags)]


RISK_FLAGS_DESCRIPTION = (
    "Machine-readable risk codes (RiskFlag), without duplicates, in declaration "
    "order; empty when nothing applies. See docs/risk-flags.md."
)

# Field type for model results: validated into ordered_flags order.
RiskFlags = Annotated[
    List[RiskFlag],
    AfterValidator(ordered_flags),
    Field(default_factory=list, description=RISK_FLAGS_DESCRIPTION),
]
