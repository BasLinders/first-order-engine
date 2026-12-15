"""
Shared pieces of the calibration suite (roadmap C1.3).

A cell is one claim of one method at one point of a grid: its Monte Carlo estimate is compared
with the nominal value at a tolerance of 4 Monte Carlo standard errors, computed at the nominal
value. "at_most" claims fail only when the estimate is too high, "exactly" claims fail on either
side, and "reference" rows are recorded for the validation page but never gated.

Seeds come from the cell id, so adding a cell changes no other cell's draws; the environment
variable FOE_CALIBRATION_SEED offsets every seed to rerun the suite on fresh draws.

Where the rate can be computed exactly (a fixed-horizon test on binomial counts, by enumerating
the outcomes), the cell holds the exact value to the same band a Monte Carlo cell of
EXACT_BAND_REPS replicates gets, so verdicts compare across engines. Exact cells have no seed and
do not depend on the NumPy version.

Design: docs/dev/design/calibration-gate.md, section 3.
"""

import dataclasses
import hashlib
import math
import os
from dataclasses import dataclass
from typing import Optional

TOLERANCE_SE = 4.0
EXACT_BAND_REPS = 20_000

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
    method: str = "monte_carlo"
    slack: float = 0.0

    def message(self) -> str:
        extra = f" + {self.slack:g}" if self.slack else ""
        return (
            f"{self.cell_id}: {self.method} estimate {self.estimate:.4f}, nominal "
            f"{self.nominal:.4f} ({self.kind}), tolerance {TOLERANCE_SE:g} x MC SE "
            f"{self.mc_se:.4f}{extra}"
        )


def evaluate(
    engine: str, claim: str, kind: str, nominal: float, estimate: float, reps: int,
    seed: int, cid: str, slack: float = 0.0, method: str = "monte_carlo",
    se: Optional[float] = None,
) -> CellResult:
    """Apply the pass rule of the cell's kind. slack widens the band (only cells that carried
    one before the suite existed use it). se replaces the binomial MC standard error for a cell
    whose estimate is a mean rather than a rate (the standard deviation over sqrt(reps))."""
    se = mc_se(nominal, reps) if se is None else float(se)
    band = TOLERANCE_SE * se + slack
    if kind == AT_MOST:
        passed: Optional[bool] = bool(estimate <= nominal + band)
    elif kind == EXACTLY:
        passed = bool(abs(estimate - nominal) <= band)
    elif kind == REFERENCE:
        passed = None
    else:
        raise ValueError(f"Unknown claim kind {kind!r}.")
    return CellResult(
        cell_id=cid, engine=engine, claim=claim, kind=kind, nominal=nominal,
        estimate=float(estimate), mc_se=se, reps=reps, seed=seed, passed=passed,
        method=method, slack=slack,
    )


def evaluate_exact(
    engine: str, claim: str, kind: str, nominal: float, value: float, cid: str,
    slack: float = 0.0,
) -> CellResult:
    """An exactly computed rate, held to the band of an EXACT_BAND_REPS-replicate cell."""
    row = evaluate(engine, claim, kind, nominal, value, EXACT_BAND_REPS, 0, cid, slack,
                   method="exact")
    return dataclasses.replace(row, reps=0)
