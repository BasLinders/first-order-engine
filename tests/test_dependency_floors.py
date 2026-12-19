"""The minimum-versions CI job tests exactly the dependency floors that pyproject.toml declares."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _floors():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.M | re.S).group(1)
    return dict(re.findall(r'"([A-Za-z0-9_.-]+)>=([0-9.]+)"', block))


def _minimum_versions():
    lines = (ROOT / ".github" / \
             "minimum-versions.txt").read_text(encoding="utf-8").splitlines()
    pins = [line.split("==")
                       for line in lines if line.strip() and not line.startswith("#")]
    return {name.strip(): version.strip() for name, version in pins}


def test_minimum_versions_are_the_floors():
    floors = _floors()
    pinned = _minimum_versions()
    assert set(pinned) == {"numpy", "scipy", "pandas"}
    assert {name: floors[name] for name in pinned} == pinned
