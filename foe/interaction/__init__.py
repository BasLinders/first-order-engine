"""
foe.interaction: interaction between concurrent experiments --
factorial binomial GLM and pairwise interaction screen.

Import from this package (``from foe.interaction import InteractionEngine``); the
submodules are an implementation detail.
"""

from foe.interaction.engine import InteractionEngine

__all__ = [
    "InteractionEngine",
]
