"""
foe.frequentist: frequentist inference for conversion experiments -- z-test
synthesis, variance reduction, power, decision risk, monetary impact,
confidence intervals and Boschloo's exact test.

Import from this package (``from foe.frequentist import FrequentistEngine``);
the submodules are an implementation detail, except ``risk``, which is public
as a module (``from foe.frequentist import risk``).
"""

from foe.frequentist import risk
from foe.frequentist.boschloo import BoschlooEngine
from foe.frequentist.confidence import (
    compute_interval_difference,
    compute_mover_relative_interval,
    compute_newcombe_interval,
    compute_non_inferiority,
    compute_relative_interval,
)
from foe.frequentist.engine import FrequentistEngine
from foe.frequentist.inference import apply_dunnett, apply_sidak

__all__ = [
    "BoschlooEngine",
    "FrequentistEngine",
    "apply_dunnett",
    "apply_sidak",
    "compute_interval_difference",
    "compute_mover_relative_interval",
    "compute_newcombe_interval",
    "compute_non_inferiority",
    "compute_relative_interval",
    "risk",
]
