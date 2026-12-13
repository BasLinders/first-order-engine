"""
Shared pieces of the calibration suite (roadmap C1.3).

A cell is one claim of one method at one point of a grid: its Monte Carlo estimate is compared
with the nominal value at a tolerance of 4 Monte Carlo standard errors, computed at the nominal
value. "at_most" claims fail only when the estimate is too high, "exactly" claims fail on either
side, and "reference" rows are recorded for the validation page but never gated.

Seeds come from the cell id, so adding a cell changes no other cell's draws; the environment
variable FOE_CALIBRATION_SEED offsets every seed to rerun the suite on fresh draws.

Design: docs/dev/design/calibration-gate.md, section 3.
"""

import hashlib
import math
import os
from dataclasses import dataclass
from typing import Optional

TOLERANCE_SE = 4.0

AT_MOST = "at_most"
EXACTLY = "exactly"
REFERENCE = "reference"


def cell_id(engine: str, claim: str, **grid) -> str:
    """Stable id of a cell: engine, claim and the grid values in key order."""
    values = ",".join(f"{k}={grid[k]}" for k in sorted(grid))
    return f"{engine}/{claim}/{values}"


def seed_for(cid: str) -> int:
    """Seed of a cell: a hash of its id, plus FOE_CALIBRATION_SEED (default 0)."""
    base = int(hashlib.sha256(cid.encode("utf-8")).hexdigest()[:12], 16)
    return base + int(os.environ.get("FOE_CALIBRATION_SEED", "0"))


def mc_se(nominal: float, reps: int) -> float:
    """Monte Carlo standard error of a rate estimated from reps draws, at the nominal rate."""
    return math.sqrt(nominal * (1.0 - nominal) / reps)


@dataclass(frozen=True)
class CellResult:
    """One row of the calibration report."""

    cell_id: str
    engine: str
    claim: str
    kind: str
    nominal: float
    estimate: float
    mc_se: float
    reps: int
    seed: int
    passed: Optional[bool]

    def message(self) -> str:
        return (
            f"{self.cell_id}: estimate {self.estimate:.4f}, nominal {self.nominal:.4f} "
            f"({self.kind}), tolerance {TOLERANCE_SE:g} x MC SE {self.mc_se:.4f}"
        )


def evaluate(
    engine: str, claim: str, kind: str, nominal: float, estimate: float, reps: int,
    seed: int, cid: str,
) -> CellResult:
    """Apply the pass rule of the cell's kind."""
    se = mc_se(nominal, reps)
    if kind == AT_MOST:
        passed: Optional[bool] = bool(estimate <= nominal + TOLERANCE_SE * se)
    elif kind == EXACTLY:
        passed = bool(abs(estimate - nominal) <= TOLERANCE_SE * se)
    elif kind == REFERENCE:
        passed = None
    else:
        raise ValueError(f"Unknown claim kind {kind!r}.")
    return CellResult(
        cell_id=cid, engine=engine, claim=claim, kind=kind, nominal=nominal,
        estimate=float(estimate), mc_se=se, reps=reps, seed=seed, passed=passed,
    )
