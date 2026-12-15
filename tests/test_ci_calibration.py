"""The calibration CI job runs every calibration module, and the default test run skips them."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ci_modules():
    text = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    block = re.search(r"^  calibration:\n(.*?)(?=^  \S|\Z)", text, re.M | re.S).group(1)
    listed = re.search(r"^ +module:\n((?: +- \S+\n)+)", block, re.M).group(1)
    return sorted(line.strip()[2:] for line in listed.splitlines())


def test_ci_runs_every_calibration_module():
    modules = sorted(p.stem for p in (ROOT / "tests" / "calibration").glob("test_*.py"))
    assert _ci_modules() == modules


def test_default_run_skips_calibration():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"""^addopts = .*-m "not calibration\"""", text, re.M)
