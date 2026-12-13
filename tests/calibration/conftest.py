"""
Calibration suite fixtures: every cell adds its row to the session report, which is written
as JSON when pytest runs with --calibration-report=PATH (the input of the validation page, A10).
"""

import dataclasses
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def calibration_report(request):
    """A list collecting one CellResult per cell; written at the end of the session."""
    rows = []
    yield rows
    path = request.config.getoption("--calibration-report")
    if path and rows:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(rows, key=lambda r: r.cell_id)
        out.write_text(
            json.dumps([dataclasses.asdict(r) for r in rows], indent=2) + "\n",
            encoding="utf-8",
        )
