"""
foe.sequential: sequential testing -- mSPRT (SequentialEngine) and
group-sequential designs (GSDEngine).

Import from this package (``from foe.sequential import SequentialEngine``); the
submodules are an implementation detail.
"""

from foe.sequential.engine import TestType, SequentialEngine
from foe.sequential.gsd_engine import GSDEngine, GSDSpendingMethod

__all__ = [
    "GSDEngine",
    "GSDSpendingMethod",
    "SequentialEngine",
    "TestType",
]
