"""
Worked case: Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer & Dmitriev (2019), "Diagnosing
sample ratio mismatch in online controlled experiments: a taxonomy and rules of thumb for
practitioners", KDD 2019, doi:10.1145/3292500.3330722 (numbers only, with this citation).

Roadmap C1.6, docs/dev/design/worked-cases.md section 4.2.
"""

from foe.srm import SRMEngine


def test_sample_ratio_mismatch():
    """
    Section 1: 821,588 against 815,482 users under an expected 50/50 split; "the probability
    that it happened by chance is less than 1 in 500k". A bound, checked as a bound.
    """
    check = SRMEngine().calculate_chi_squared([821_588, 815_482], [0.5, 0.5])
    assert check.p_value < 1 / 500_000
    assert check.is_mismatch
