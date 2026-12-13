"""Settings echo helpers shared by the engines that take an ExperimentInput (roadmap item A5)."""

from typing import Any, List, Optional

from foe.core.input_hash import arm_counts_hash
from foe.core.models import AnalysisSettings, Correction, ExperimentInput, RiskFlag
from foe.core.models.settings import echo


def correction_for(num_variants: int) -> Correction:
    """Šidák for three or more variants (apply_sidak), none for two."""
    return Correction.SIDAK if num_variants > 2 else Correction.NONE


def experiment_settings(
    data: ExperimentInput,
    alpha_per_comparison: Optional[float] = None,
    **settings: Any,
) -> AnalysisSettings:
    """
    AnalysisSettings for an ExperimentInput: input_hash of the arm counts,
    look_id, and alpha / correction / alternative of a test when
    alpha_per_comparison is given.
    """
    if alpha_per_comparison is not None:
        settings.update(
            alpha=1.0 - data.confidence_level,
            alpha_per_comparison=alpha_per_comparison,
            correction=correction_for(len(data.visitors)),
            alternative=data.alternative,
        )
    return echo(
        arm_counts_hash(data.visitors, data.conversions),
        look_id=data.look_id,
        **settings,
    )


def peeking_flags(look_id: Optional[str]) -> List[RiskFlag]:
    """
    fixed_horizon_peeking when a fixed-horizon test is given a look_id: the
    caller analyses the data more than once, and a fixed-horizon p-value and
    interval lose their nominal error rate under repeated looks (roadmap A5).
    """
    return [RiskFlag.FIXED_HORIZON_PEEKING] if look_id is not None else []
