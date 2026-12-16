"""
First Order Engine: statistics for conversion experiments.

``from foe import analyze`` gives the one entry point for an experiment (``foe.analysis``).
The engines live in their packages (``foe.frequentist``, ``foe.bayesian``,
``foe.sequential``, ...). ``analyze`` is loaded on first use, so ``import foe`` alone
imports no engine.
"""

from typing import Any

__all__ = ["analyze"]


def __getattr__(name: str) -> Any:
    if name == "analyze":
        from foe.analysis import analyze

        return analyze
    raise AttributeError(f"module 'foe' has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + __all__)
