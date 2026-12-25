"""PretestEngine: the public facade over the pretest planning modules."""

from foe.pretest import conclusions as _conclusions
from foe.pretest import core as _core
from foe.pretest import mde as _mde
from foe.pretest import power as _power
from foe.pretest import sample_size as _sample_size


class PretestEngine:
    r"""
    Calculates Sample Size, Minimum Detectable Effect (MDE), power, and duration
    for A/B/n tests on binomial (conversion) or continuous (revenue, items) KPIs.
    Stateless and optimized for Cloud environments; returns JSON-safe dicts.

    All planning math is expressed in terms of a per-unit (mean, variance):

    * Binomial: mean \(= p\), variance \(= p(1 - p)\)
    * Continuous: mean \(= \mu\), variance \(= \sigma^2\)

    so the binomial and continuous paths share one set of formulas. The
    binomial public methods retain their original signatures and outputs.
    """

    # ------------------------------------------------------------------ #
    # Conclusion strings
    # ------------------------------------------------------------------ #

    generate_sample_size_conclusion = staticmethod(
        _conclusions.generate_sample_size_conclusion)
    generate_mde_table_conclusion = staticmethod(
        _conclusions.generate_mde_table_conclusion)
    generate_power_conclusion = staticmethod(_conclusions.generate_power_conclusion)

    # ------------------------------------------------------------------ #
    # Critical-value helpers
    # ------------------------------------------------------------------ #

    holm_bonferroni_correction = staticmethod(_core.holm_bonferroni_correction)
    get_z_alpha = staticmethod(_core.get_z_alpha)

    # ------------------------------------------------------------------ #
    # Moment-based core (shared by binomial and continuous)
    # ------------------------------------------------------------------ #

    relative_mde = staticmethod(_core.relative_mde)
    _relative_mde_binomial = staticmethod(_core._relative_mde_binomial)
    _sample_size_per_variant = staticmethod(_core._sample_size_per_variant)
    _power_two_sample = staticmethod(_core._power_two_sample)
    compound_per_visitor_moments = staticmethod(_core.compound_per_visitor_moments)
    per_visitor_moments = staticmethod(_core.per_visitor_moments)
    sample_skewness = staticmethod(_core.sample_skewness)
    skewness_growth_ratio = staticmethod(_core.skewness_growth_ratio)

    # ------------------------------------------------------------------ #
    # MDE tables
    # ------------------------------------------------------------------ #

    calculate_mde_table = staticmethod(_mde.calculate_mde_table)
    calculate_mde_table_continuous = staticmethod(_mde.calculate_mde_table_continuous)
    calculate_mde_table_rpv = staticmethod(_mde.calculate_mde_table_rpv)

    # ------------------------------------------------------------------ #
    # Sample size
    # ------------------------------------------------------------------ #

    calculate_fixed_sample_size = staticmethod(_sample_size.calculate_fixed_sample_size)
    calculate_fixed_sample_size_continuous = staticmethod(
        _sample_size.calculate_fixed_sample_size_continuous)
    calculate_fixed_sample_size_rpv = staticmethod(
        _sample_size.calculate_fixed_sample_size_rpv)
    calculate_tail_sample_size = staticmethod(_sample_size.calculate_tail_sample_size)

    # ------------------------------------------------------------------ #
    # Power
    # ------------------------------------------------------------------ #

    calculate_power_binomial = staticmethod(_power.calculate_power_binomial)
    calculate_power_continuous = staticmethod(_power.calculate_power_continuous)
    calculate_power_rpv = staticmethod(_power.calculate_power_rpv)

    # ------------------------------------------------------------------ #
    # Seasonal MDE (consumes TrafficForecastingEngine output)
    # ------------------------------------------------------------------ #

    calculate_mde_from_forecast = staticmethod(_mde.calculate_mde_from_forecast)
