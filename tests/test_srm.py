"""SRMEngine.diagnose_segments: segment-level sample-ratio checks."""

import pandas as pd
import pytest

from foe.srm import SRMEngine


def _visits(rows):
    """rows: (device, variant, count) -> one row per visitor."""
    return pd.DataFrame(
        [{"device": d, "variant": v} for d, v, n in rows for _ in range(n)]
    )


def test_segment_missing_a_variant_is_flagged_not_skipped():
    df = _visits([
        ("desktop", "A", 500), ("desktop", "B", 500),
        ("mobile", "A", 400),  # B never reached mobile: the worst possible SRM
    ])
    report = SRMEngine().diagnose_segments(df, ["device"], "variant", [0.5, 0.5])

    by_segment = {r["segment"]: r for r in report}
    assert set(by_segment) == {"desktop", "mobile"}
    assert by_segment["mobile"]["status"] == "FAIL (SRM)"
    assert by_segment["desktop"]["status"] == "PASS"
    assert report[0]["segment"] == "mobile"  # worst first


def test_expected_ratio_follows_sorted_variant_labels():
    # 'B' sorts before 'C', so [0.25, 0.75] means B 25%, C 75%.
    df = _visits([("all", "C", 750), ("all", "B", 250)])
    report = SRMEngine().diagnose_segments(df, ["device"], "variant", [0.25, 0.75])
    assert report[0]["status"] == "PASS"


def test_expected_ratio_length_must_match_variants():
    df = _visits([("all", "A", 10), ("all", "B", 10), ("all", "C", 10)])
    with pytest.raises(ValueError, match="one weight per variant"):
        SRMEngine().diagnose_segments(df, ["device"], "variant", [0.5, 0.5])
