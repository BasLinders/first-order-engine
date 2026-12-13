"""
Key-by-key descriptions of the results FOE returns as plain dicts (roadmap
item A3).

These TypedDicts document the dicts and give them a JSON schema
(``foe.schemas``); the functions still return ordinary dicts. Serialize them
with ``foe.schemas.to_json``, not ``json.dumps``: it writes non-finite values
as "Infinity", "-Infinity" and "NaN", which ``json.dumps`` would write as
invalid JSON.
"""

from typing import List, Optional, Union

from typing_extensions import TypedDict

from foe.core.models.base import SchemaVersion
from foe.core.models.flags import RiskFlag
from foe.core.models.settings import AnalysisSettingsDict

# Variant labels come from the caller's data: strings, or integers.
Label = Union[str, int]


class LinAdjustmentRow(TypedDict):
    """One challenger of FrequentistEngine.run_lin_adjustment."""

    variant: Label
    control: Label
    p_value: float
    alpha: float
    is_significant: bool
    absolute_lift: float
    relative_lift: Optional[float]
    ci: List[float]
    std_err: float
    ci_relative: Optional[List[float]]
    ci_relative_method: Optional[str]
    risk_flags: List[RiskFlag]
    analysis_settings: AnalysisSettingsDict
    schema_version: SchemaVersion


class SrmCheck(TypedDict):
    """SRMEngine.calculate_chi_squared."""

    p_value: float
    is_mismatch: bool
    severity: float
    conclusion: str
    risk_flags: List[RiskFlag]
    analysis_settings: AnalysisSettingsDict
    schema_version: SchemaVersion


class SrmSegmentRow(TypedDict):
    """One segment of SRMEngine.diagnose_segments."""

    dimension: str
    segment: str
    total_segment_visitors: int
    p_value: float
    severity: float
    status: str
    conclusion: str
    risk_flags: List[RiskFlag]
    analysis_settings: AnalysisSettingsDict
    schema_version: SchemaVersion


class InteractionTerm(TypedDict):
    """One model term of InteractionEngine.run_interaction_analysis."""

    term: str
    raw_term: str
    is_interaction: bool
    coefficient: float
    std_err: float
    z_score: float
    p_value: float
    is_significant: bool
    conclusion: str
    risk_flags: List[RiskFlag]
    analysis_settings: AnalysisSettingsDict
    schema_version: SchemaVersion


class InteractionScreenTerm(TypedDict):
    """One interaction term of InteractionEngine.screen_pairwise_interactions."""

    term: str
    raw_term: str
    coefficient: float
    std_err: float
    z_score: float
    p_value: float
    is_interaction: bool
    test_pair: List[str]
    pair_chi2: float
    pair_df: int
    pair_p_value: float
    q_value: float
    is_significant: bool
    conclusion: str
    risk_flags: List[RiskFlag]
    analysis_settings: AnalysisSettingsDict
    schema_version: SchemaVersion


__all__ = [
    "InteractionScreenTerm",
    "InteractionTerm",
    "LinAdjustmentRow",
    "SrmCheck",
    "SrmSegmentRow",
]
