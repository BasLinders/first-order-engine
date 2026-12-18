"""
``analyze()``: one entry point for a conversion experiment (roadmap item A4b; design note
docs/dev/design/analyze-facade.md, section 4).

It runs the sample ratio mismatch check and then one method, and returns one
``AnalysisResult``. Every number comes from an existing engine, unchanged: the facade builds
the engine's input, calls it and collects the results. It keeps no state and writes no files.
"""

from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from foe.analysis.recommend import recommend as recommend_action
from foe.bayesian import BayesianEngine, BetaPrior, History, LiftPrior
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisMethod,
    AnalysisResult,
    AnalysisSettings,
    ArmSummary,
    BayesianOptions,
    ExactOptions,
    ExperimentInput,
    GroupSequentialOptions,
    SequentialDataPoint,
    SequentialOptions,
)
from foe.core.models.analysis import OPTIONS_FOR, MethodOptions
from foe.core.models.flags import ordered_flags
from foe.frequentist import BoschlooEngine, FrequentistEngine
from foe.sequential import GSDEngine, SequentialEngine, TestType
from foe.srm import SRMEngine

DEFAULT_ALPHA = 0.05
# Level of the SRM check: FOE's SRM alpha, as SRMEngine.calculate_chi_squared's default.
SRM_ALPHA = 0.01

_SEQUENTIAL = (AnalysisMethod.SEQUENTIAL, AnalysisMethod.GROUP_SEQUENTIAL)


def analyze(
    variants: Sequence[str],
    visitors: Sequence[int],
    conversions: Sequence[int],
    method: Union[AnalysisMethod, str] = AnalysisMethod.FIXED,
    expected_split: Optional[Sequence[float]] = None,
    alpha: Optional[float] = None,
    look_id: Optional[str] = None,
    looks: Optional[Sequence[SequentialDataPoint]] = None,
    options: Union[MethodOptions, Dict[str, Any], None] = None,
    recommend: bool = False,
) -> AnalysisResult:
    """
    Analyses one conversion metric of an A/B/n experiment: the SRM check, then ``method``.

    Args:
        variants: Variant labels, the control first.
        visitors: Visitors per variant, in the order of ``variants``.
        conversions: Conversions per variant, in the order of ``variants``.
        method: ``fixed`` (score test, ``FrequentistEngine.run_synthesis``), ``exact``
            (Boschloo, ``BoschlooEngine``), ``bayesian`` (``BayesianEngine``), ``sequential``
            (mixture sequential test, ``SequentialEngine``) or ``group_sequential``
            (``GSDEngine``).
        expected_split: Planned traffic weights per variant for the SRM check; None: equal.
        alpha: Significance level before the correction across challengers; None: 0.05. The
            Bayesian method has no level and raises if one is given.
        look_id: Your identifier for this look at the data, echoed in analysis_settings. On
            ``fixed`` and ``exact`` it adds ``fixed_horizon_peeking``.
        looks: Cumulative counts per variant and date, required for the two sequential
            methods (and refused by the others). Every variant needs looks, and each variant's
            latest look must equal its ``visitors`` and ``conversions``.
        options: The method's options model (or a dict of its fields): ``FixedOptions``,
            ``ExactOptions``, ``BayesianOptions``, ``SequentialOptions`` (``tau`` required)
            or ``GroupSequentialOptions`` (``max_visitors`` required). None: the defaults.
        recommend: Also fill ``recommendation`` with ``foe.analysis.recommend(result)``: the
            action the result supports, per challenger and overall, with its evidence.
            False (default): ``recommendation`` is None.

    Returns:
        AnalysisResult: ``srm``; one comparison per challenger in arm order; ``risk_flags``,
        the union of every part's flags (``srm_detected`` gates the comparisons: explain the
        mismatch before reading them); ``analysis_settings``, the method's echo with
        ``srm_alpha`` and ``expected_ratio``; ``recommendation`` when ``recommend`` is true.

    Raises:
        ValueError: On invalid counts or labels, options of another method, an ``alpha``
            with the Bayesian method, or ``looks`` missing, given to a method that does not
            take them, or disagreeing with the counts.
    """
    method = AnalysisMethod(method)
    variants = _labels(variants, len(visitors))
    opts = _options(method, options)
    alpha = _alpha(method, alpha)
    expected = _expected_split(expected_split, len(variants))

    data = ExperimentInput(
        visitors=list(visitors),
        conversions=list(conversions),
        alternative=getattr(opts, "alternative", AlternativeHypothesis.TWO_SIDED),
        confidence_level=1.0 - (alpha if alpha is not None else DEFAULT_ALPHA),
        reduction_factor=getattr(opts, "reduction_factor", 1.0),
        labels=variants,
        look_id=look_id,
    )
    frame = _looks_frame(method, looks, data)

    srm = SRMEngine.calculate_chi_squared(list(data.visitors), expected, alpha=SRM_ALPHA)
    comparisons = _run(method, opts, data, alpha, frame)

    settings = comparisons[0].analysis_settings
    settings = AnalysisSettings(
        **settings.model_dump(exclude={"srm_alpha", "expected_ratio"}),
        srm_alpha=SRM_ALPHA,
        expected_ratio=expected,
    )
    flags = list(srm.risk_flags)
    for comparison in comparisons:
        flags += comparison.risk_flags
    result = AnalysisResult(
        method=method,
        arms=[
            ArmSummary(label=label, visitors=n, conversions=x, rate=x / n)
            for label, n, x in zip(variants, data.visitors, data.conversions)
        ],
        srm=srm,
        comparisons=comparisons,
        risk_flags=ordered_flags(flags),
        analysis_settings=settings,
    )
    if recommend:
        result = result.model_copy(update={"recommendation": recommend_action(result)})
    return result


# --------------------------------------------------------------------- #
#  Input checks
# --------------------------------------------------------------------- #

def _labels(variants: Sequence[str], n_arms: int) -> List[str]:
    labels = list(variants)
    if not all(isinstance(v, str) and v for v in labels):
        raise ValueError("variants must be non-empty strings.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"variants must be unique; got {labels}.")
    if len(labels) != n_arms:
        raise ValueError(
            f"variants has {len(labels)} labels for {n_arms} visitor counts."
        )
    return labels


def _options(
    method: AnalysisMethod, options: Union[MethodOptions, Dict[str, Any], None]
) -> MethodOptions:
    cls = OPTIONS_FOR[method]
    if options is None:
        required = [n for n, f in cls.model_fields.items() if f.is_required()]
        if required:
            raise ValueError(
                f"method {method.value!r} needs {cls.__name__} with {', '.join(required)}."
            )
        return cls()
    if isinstance(options, dict):
        return cls.model_validate(options)
    if not isinstance(options, cls):
        raise ValueError(
            f"method {method.value!r} takes {cls.__name__}, got {type(options).__name__}."
        )
    return options


def _alpha(method: AnalysisMethod, alpha: Optional[float]) -> Optional[float]:
    if method == AnalysisMethod.BAYESIAN:
        if alpha is not None:
            raise ValueError(
                "The Bayesian method has no significance level; leave alpha=None."
            )
        return None
    alpha = DEFAULT_ALPHA if alpha is None else float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1; got {alpha}.")
    return alpha


def _expected_split(split: Optional[Sequence[float]], n_arms: int) -> List[float]:
    if split is None:
        return [1.0] * n_arms
    weights = [float(w) for w in split]
    if len(weights) != n_arms:
        raise ValueError(f"expected_split has {len(weights)} weights for {n_arms} variants.")
    if not all(w > 0 for w in weights):
        raise ValueError(f"expected_split weights must be positive; got {weights}.")
    return weights


def _looks_frame(
    method: AnalysisMethod,
    looks: Optional[Sequence[SequentialDataPoint]],
    data: ExperimentInput,
) -> Optional[pd.DataFrame]:
    """The looks as the sequential engines' DataFrame, after checking them against the
    counts; None for the other methods."""
    if method not in _SEQUENTIAL:
        if looks is not None:
            raise ValueError(f"method {method.value!r} takes no looks.")
        return None
    if not looks:
        raise ValueError(f"method {method.value!r} needs looks: cumulative counts per date.")
    points = [
        p if isinstance(p, SequentialDataPoint) else SequentialDataPoint.model_validate(p)
        for p in looks
    ]
    labels = list(data.labels)
    unknown = sorted({p.variant_name for p in points} - set(labels))
    if unknown:
        raise ValueError(f"looks name variants not in variants: {unknown}.")
    seen = set()
    latest: Dict[str, SequentialDataPoint] = {}
    for p in points:
        key = (p.variant_name, p.date)
        if key in seen:
            raise ValueError(f"looks has two rows for {p.variant_name!r} on {p.date}.")
        seen.add(key)
        if p.variant_name not in latest or p.date > latest[p.variant_name].date:
            latest[p.variant_name] = p
    for label, n, x in zip(labels, data.visitors, data.conversions):
        if label not in latest:
            raise ValueError(f"looks has no rows for variant {label!r}.")
        last = latest[label]
        if (last.visitors, last.conversions) != (n, x):
            raise ValueError(
                f"The latest look of {label!r} ({last.date}: {last.visitors} visitors, "
                f"{last.conversions} conversions) differs from its counts ({n}, {x})."
            )
    return pd.DataFrame(
        {
            "measurement_date": [p.date for p in points],
            "variant_name": [p.variant_name for p in points],
            "visitors": [p.visitors for p in points],
            "conversions": [p.conversions for p in points],
        }
    )


# --------------------------------------------------------------------- #
#  Methods
# --------------------------------------------------------------------- #

def _run(
    method: AnalysisMethod,
    opts: MethodOptions,
    data: ExperimentInput,
    alpha: Optional[float],
    frame: Optional[pd.DataFrame],
) -> list:
    if method == AnalysisMethod.FIXED:
        return FrequentistEngine.run_synthesis(data)
    if method == AnalysisMethod.EXACT:
        assert isinstance(opts, ExactOptions)
        engine = BoschlooEngine(
            max_visitors_per_arm=opts.max_visitors_per_arm,
            sampling_points=opts.sampling_points,
        )
        return engine.run(data)
    if method == AnalysisMethod.BAYESIAN:
        assert isinstance(opts, BayesianOptions)
        return BayesianEngine().run_probability_analysis(
            data,
            beta_prior=BetaPrior(**opts.beta_prior.model_dump()) if opts.beta_prior else None,
            lift_prior=LiftPrior(**opts.lift_prior.model_dump()) if opts.lift_prior else None,
            n_samples=opts.n_samples,
            seed=opts.seed,
            history=History(**opts.history.model_dump()) if opts.history else None,
        )
    labels = list(data.labels)
    if method == AnalysisMethod.SEQUENTIAL:
        assert isinstance(opts, SequentialOptions)
        trajectories = SequentialEngine().process_test_trajectory(
            frame,
            TestType.MULTI_SAMPLE,
            tau=opts.tau,
            alpha=alpha,
            beta=opts.type_ii_error,
            num_variants=len(labels) - 1,
            max_visitors=opts.max_visitors,
            control_group_name=labels[0],
            look_id=data.look_id,
        )
    else:
        assert isinstance(opts, GroupSequentialOptions)
        trajectories = GSDEngine().process_test_trajectory(
            frame,
            TestType.MULTI_SAMPLE,
            alpha=alpha,
            max_visitors=opts.max_visitors,
            spending_method=opts.spending_function,
            control_group_name=labels[0],
            alternative=opts.alternative,
            look_id=data.look_id,
        )
    by_name = {t.variant_name: t for t in trajectories}
    return [by_name[label] for label in labels[1:]]


__all__ = ["DEFAULT_ALPHA", "SRM_ALPHA", "analyze"]
