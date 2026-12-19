"""
Worked case: Kim (2016), "Statistical notes for clinical researchers: sample size calculation
2. Comparison of two independent proportions", Restorative Dentistry & Endodontics 41(2),
154-156, doi:10.5395/rde.2016.41.2.154 (CC BY-NC 3.0; numbers only, with this citation).

Roadmap C1.6, docs/dev/design/worked-cases.md section 4.2.
"""

from foe.pretest import PretestEngine


def test_two_proportion_sample_size():
    """
    Section 2.1: p1 = 0.2, p2 = 0.3, two-sided alpha 0.05, power 0.8, equal arms: "approximately
    291 subjects per group" from the unpooled formula (290.08 with z rounded to 1.96 and 0.84).
    FOE's planner uses the same formula with exact normal quantiles (290.4), also 291.
    """
    result = PretestEngine.calculate_fixed_sample_size(
        baseline_cr=0.2, mde_relative=0.5, num_variants=2, alpha=0.05, power=0.8
    )
    assert result["n_per_variant"] == 291
