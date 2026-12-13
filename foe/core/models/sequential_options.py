"""Enums of the sequential and group-sequential engines, in their own module so that
``AnalysisSettings`` can use them without an import cycle."""

from enum import Enum


class GSDSpendingMethod(str, Enum):
    """Lan-DeMets spending function of a group-sequential test."""

    POCOCK = "pocock"
    OBRIEN_FLEMING = "obrien_fleming"


class SequentialStatus(str, Enum):
    """Decision of the mixture sequential test (mSPRT) at one look."""

    WINNER = "winner"
    SIGNIFICANT_LOSS = "significant_loss"
    LOSER = "loser"
    CONTINUE = "continue"
    CAP_REACHED = "cap_reached"


class GroupSequentialStatus(str, Enum):
    """Decision of the group-sequential test at one look."""

    SIGNIFICANT = "significant"
    CONTINUE = "continue"
    CAP_REACHED = "cap_reached"


__all__ = ["GSDSpendingMethod", "GroupSequentialStatus", "SequentialStatus"]
