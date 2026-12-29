"""
``analyze()``: one entry point for an experiment on a conversion rate (roadmap item A4b; design
note docs/dev/design/analyze-facade.md, section 4) or a mean per visitor (A12;
docs/dev/design/continuous-primary.md).

It runs the sample ratio mismatch check and then one method, and returns one
``AnalysisResult``. Every number comes from an existing engine, unchanged: the facade builds
the engine's input, calls it and collects the results. It keeps no state and writes no files.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from foe.analysis.exposure import attach_exposure
from foe.analysis.means import as_sums, check_plan_kind, check_routes, run_means
from foe.analysis.plan import as_plan, check as check_plan, resolve
from foe.analysis.recommend import recommend as recommend_action
from foe.analysis.roles import attach
from foe.analysis.rope import attach_rope
from foe.analysis.sensitivity import verdicts
from foe.analysis.trigger import as_dilution, attach_dilution, check_dilution
from foe.bayesian import BayesianEngine, BetaPrior, History, LiftPrior, MixtureLiftPrior
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisMethod,
    AnalysisPlan,
    AnalysisResult,
    AnalysisSettings,
    ArmSummary,
    ArmValues,
    BayesianOptions,
    Correction,
    ExactOptions,
    ExperimentInput,
    GroupSequentialOptions,
    MeanSums,
    MetricGate,
    MetricKind,
    MetricSpec,
    Dilution,
    Exposure,
    RopeSettings,
    RiskFlag,
    SensitivityCheck,
    SequentialDataPoint,
    SequentialOptions,
)
from foe.core.models.options import OPTIONS_FOR, MethodOptions
from foe.core.models.plan import check_metric_kind
from foe.core.models.flags import ordered_flags
from foe.core.models.methods import DEFAULT_ALPHA, FIXED_HORIZON
from foe.frequentist import BoschlooEngine, FrequentistEngine
from foe.sequential import GSDEngine, SequentialEngine, TestType
from foe.srm import SRMEngine

# Level of the SRM check: FOE's SRM alpha, as SRMEngine.calculate_chi_squared's default.
SRM_ALPHA = 0.01

_SEQUENTIAL = (AnalysisMethod.SEQUENTIAL, AnalysisMethod.GROUP_SEQUENTIAL)


def analyze(
    variants: Sequence[str],
    visitors: Sequence[int],
    conversions: Sequence[int],
    method: Union[AnalysisMethod, str, None] = None,
    expected_split: Optional[Sequence[float]] = None,
    alpha: Optional[float] = None,
    look_id: Optional[str] = None,
    looks: Optional[Sequence[SequentialDataPoint]] = None,
    options: Union[MethodOptions, Dict[str, Any], None] = None,
    recommend: bool = False,
    sensitivity: Optional[Sequence[Union[AnalysisMethod, str, MethodOptions]]] = None,
    plan: Union[AnalysisPlan, Dict[str, Any], None] = None,
    plan_hash: Optional[str] = None,
    metric: Optional[str] = None,
    secondary: Optional[Mapping[str, Any]] = None,
    guardrails: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Sequence[Union[MetricSpec, Dict[str, Any]]]] = None,
    metric_correction: Union[Correction, str, None] = None,
    rope: Union[RopeSettings, Dict[str, Any], None] = None,
    metric_gate: Union[MetricGate, str, None] = None,
    exposure: Union[Exposure, Dict[str, Any], None] = None,
    dilution: Union[Dilution, Dict[str, Any], None] = None,
    values: Optional[Sequence[Union[ArmValues, Dict[str, Any]]]] = None,
) -> AnalysisResult:
    """
    Analyses one conversion metric, or with ``values`` one mean per visitor (revenue per visitor),
    of an A/B/n experiment: the SRM check, then ``method``.

    Args:
        variants: Variant labels, the control first.
        visitors: Visitors per variant, in the order of ``variants``.
        conversions: Conversions per variant, in the order of ``variants``. With ``values``: the
            visitors with a positive total (the buyers).
        method: ``fixed`` (score test, ``FrequentistEngine.run_synthesis``), ``exact``
            (Boschloo, ``BoschlooEngine``), ``bayesian`` (``BayesianEngine``), ``sequential``
            (mixture sequential test, ``SequentialEngine``) or ``group_sequential``
            (``GSDEngine``). None: the plan's method, or ``fixed`` without a plan.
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
        sensitivity: Other methods to run on the same data as sensitivity checks: names
            (``"exact"``) or options models (``BayesianOptions(seed=1)``), each once and not
            the primary. Only ``fixed``, ``exact`` and ``bayesian``, and only when the primary
            is one of them. They never change the primary's comparisons or recommendation;
            ``methods_disagree`` is added when a check's verdict differs from the primary's.
        recommend: Also fill ``recommendation`` with ``foe.analysis.recommend(result)``: the
            action the result supports, per challenger and overall, with its evidence.
            False (default): ``recommendation`` is None.
        plan: The ``AnalysisPlan`` written before the data (or a dict of its fields). It
            supplies ``method``, ``alpha``, ``options``, ``expected_split`` and
            ``sensitivity`` when they are not given; a given one that differs, and every
            other difference from the plan, is listed in ``plan_check`` and flagged
            (``metric_added_post_hoc``, ``method_changed``, ``alpha_changed``,
            ``options_changed``, ``arms_changed``, ``stopped_before_plan``).
        plan_hash: The plan's hash as recorded before the data; raises if the plan's hash
            differs. Needs ``plan``.
        metric: The metric analysed, checked against the plan's ``primary_metric``; None:
            the plan's. Needs ``plan``.
        secondary: Secondary metrics: a mapping from a name to that metric's result from any
            engine (an ``AnalysisResult``, a list of comparisons of one kind, a
            ``ContinuousMetricResult`` with ``mean_comparisons``, or a list of
            ``MetricEffect``), with the same control and challengers. Their two-sided p-values
            are corrected as one family over metrics and challengers (``metric_correction``)
            and reported in ``secondary``; they never change the recommendation. By default
            they are tested only when every challenger's primary test rejects
            (``metric_gate``).
        guardrails: Guardrail metrics, given as ``secondary``; each needs a ``MetricSpec`` with
            its margin (``metrics`` or the plan's). Each challenger gets ``non_inferior`` (the
            interval's lower end above -margin), ``regressed`` (its upper end below -margin) or
            ``inconclusive``, at the one-sided level of the interval's ends, with no correction
            across guardrails. ``guardrail_inconclusive`` is added when one is inconclusive.
            With ``recommend``, ship needs every guardrail non_inferior.
        metrics: ``MetricSpec`` of the secondary and guardrail metrics: role, direction
            (``lower_is_better`` turns the effects around) and scale (``relative``, the
            default, or ``difference``); a guardrail's margin. A secondary without one is
            higher-is-better on the relative scale. With a plan, a spec must equal the plan's.
        metric_correction: ``holm`` (default), ``benjamini_hochberg``,
            ``benjamini_yekutieli``, ``e_bh`` (the mixture sequential test's e-values) or
            ``none``; with a plan, its ``metric_correction`` when not given.
        metric_gate: ``serial`` (default): the secondary family is tested only when every
            challenger's primary test rejects, which holds the familywise error rate over the
            primary and the secondaries together at alpha; otherwise every secondary is
            ``gated``, with no significant effect and its adjusted p-values still reported.
            ``none``: the secondaries are tested whatever the primary shows (each family at
            alpha on its own). With a Bayesian primary, which has no test to gate on, the
            default is ``none`` and ``serial`` raises. With a plan, its ``metric_gate`` when
            not given. Guardrails are never gated.
        rope: The primary's region of practical equivalence, ``RopeSettings`` (or a dict of
            its fields): ``low`` < 0 < ``high`` on ``scale`` (``relative``, the default, or
            ``difference``). Each challenger's interval gives ``above_rope``, ``below_rope``,
            ``inside`` or ``inconclusive`` in ``rope``; the Bayesian method uses its
            equal-tailed posterior interval. With ``recommend``, a result ``inside`` the ROPE
            is not shipped. With a plan, its ``rope`` when not given; a ROPE the plan does not
            have adds ``options_changed``. A secondary metric takes its own ROPE in its
            ``MetricSpec``.
        exposure: Which assigned users received the change, ``Exposure`` (or a dict of its
            fields): per arm ``exposed`` users and their ``exposed_conversions`` (0 exposed in
            the control when it cannot receive the change). Fills ``complier_effect``: per
            challenger the effect on the compliers (the users exposed because of their
            assignment), absolute and relative, with intervals that invert the primary's test
            at its per-comparison level; ``weak_instrument`` when an interval is unbounded.
            The test of no effect is the primary's, so the decision and recommendation do not
            change. Only with ``fixed`` and ``exact``. With a plan that does not declare
            ``exposure``, adds ``options_changed``.
        dilution: For an analysis of triggered users (``visitors`` and ``conversions`` are the
            users for whom the change would show, logged in every arm, in the control
            counterfactually): all assigned users per arm, ``Dilution`` (or a dict of its
            fields) with ``visitors`` and ``conversions``. The SRM check then runs on the
            assigned users, and ``dilution`` holds per challenger the site-wide effect (the
            triggered effect times the share triggered), absolute and relative, the test of the
            untriggered users, and the check that the share triggered is the same in every arm.
            ``trigger_imbalance`` (gating) when it is not: the change moved who triggers, so the
            triggered users differ between arms; ``trigger_complement_effect`` when the
            untriggered users differ. Only with ``fixed`` and ``exact``. With a plan that does
            not declare ``trigger``, adds ``options_changed``.
        values: Makes the primary a mean per visitor: one ``ArmValues`` (or dict of its fields)
            per variant, in the order of ``variants``, with the ``sum`` and ``sum_sq`` of the
            visitors' totals, ``negative_units`` when there are refunds, and the four sums of logs
            (``sum_log``, ``sum_log_sq``, ``sum_log_cube``, ``sum_log_fourth``). Methods ``fixed``
            (``ContinuousMetricEngine.mean_test_from_sums``: the lognormal test of means when
            every arm passes the lognormality check, Welch's test otherwise or without the sums
            of logs; ``MeanTestResult``) and ``bayesian``
            (``BayesianEngine.run_mean_analysis_from_sums``). ``route`` in their options names the
            test instead. The arms then carry ``total`` and ``mean``, ``metric_kind`` is "mean",
            and ``rate`` remains the share of buyers, not the primary. A plan needs
            ``metric_kind="mean"``, and the sums of logs unless its ``route`` is "normal". Split
            revenue tests equally: with unequal arms and a heavy tail that is not lognormal,
            Welch's test finds the smaller arm worse too often.

    Returns:
        AnalysisResult: ``srm``; one comparison per challenger in arm order; ``risk_flags``,
        the union of every part's flags (``srm_detected`` gates the comparisons: explain the
        mismatch before reading them); ``analysis_settings``, the method's echo with
        ``srm_alpha``, ``expected_ratio``, ``sensitivity_methods``, ``metric_correction``,
        ``metric_gate`` and ``guardrail_alpha``; ``sensitivity``, one ``SensitivityCheck`` per sensitivity method;
        ``secondary`` and ``guardrails``, one entry per metric; ``rope`` with a ROPE;
        ``complier_effect`` with exposure counts; ``dilution`` with assigned counts;
        ``recommendation`` when
        ``recommend`` is true (from the primary and the guardrails); ``plan_check`` with a
        plan, its hash also in ``analysis_settings.plan_hash``, and ``metric_added_post_hoc``
        for a secondary or guardrail metric the plan does not list.

    Raises:
        ValueError: On invalid counts or labels, options of another method, an ``alpha``
            with the Bayesian method, ``looks`` missing, given to a method that does not
            take them, or disagreeing with the counts, or a sensitivity method that is not
            allowed (sequential, the primary, twice, or a sequential primary). The exact
            method raises above ``max_visitors_per_arm``, as a check too. Also on an invalid
            plan, a ``plan_hash`` that is not the plan's, ``plan_hash`` or ``metric`` without
            a plan, and other variants than the plan's with no ``expected_split`` when the
            plan has one. For secondary and guardrail metrics: a result FOE cannot read, other
            arms than the primary's, a level above the primary's, a one-sided secondary test,
            a guardrail without a spec or an interval, a spec or correction that differs from
            the plan's, ``e_bh`` without an e-value for every secondary effect, a
            ``metric_gate`` without secondary metrics or that differs from the plan's, and
            ``metric_gate="serial"`` with the Bayesian method. For the
            ROPE: limits not below and above 0, one that differs from the plan's, and the
            relative scale with the mixture sequential test (it has no relative interval).
            For exposure: counts that do not fit the arms (more exposed users or conversions
            than the arm has) and a method other than ``fixed`` or ``exact``. For dilution:
            assigned counts that do not hold the triggered ones, and a method other than
            ``fixed`` or ``exact``. For ``values``: sums that no data can produce or that do not
            fit the counts, another method or sensitivity method than ``fixed`` and ``bayesian``,
            ``exposure``, ``dilution``, ``reduction_factor`` or ``history``, a plan for the other
            kind of metric, and missing sums of logs where the plan or ``route`` needs them.
            ``route`` without ``values``.
    """
    if plan is None:
        if plan_hash is not None or metric is not None:
            raise ValueError("plan_hash and metric are checked against a plan; give plan.")
        method = AnalysisMethod(method) if method is not None else AnalysisMethod.FIXED
    else:
        plan = as_plan(plan)
        check_plan_kind(plan, values is not None)
        if plan_hash is not None and plan_hash != plan.plan_hash():
            raise ValueError(
                f"The plan's hash {plan.plan_hash()} differs from the recorded {plan_hash}: "
                "the plan has changed since it was recorded."
            )
        chosen = resolve(plan, variants, method, alpha, options, expected_split,
                         sensitivity, metric)
        method, alpha, options = chosen.method, chosen.alpha, chosen.options
        expected_split, sensitivity, metric = (
            chosen.expected_split, chosen.sensitivity, chosen.metric
        )
    for name, given in (("exposure", exposure), ("dilution", dilution)):
        if given is not None and values is not None:
            raise ValueError(f"{name} is for a conversion primary; it does not take values.")
        if given is not None and method not in (AnalysisMethod.FIXED, AnalysisMethod.EXACT):
            raise ValueError(
                f"{name} needs a fixed-horizon primary (fixed or exact); got {method.value!r}."
            )
    variants = _labels(variants, len(visitors))
    opts = _options(method, options)
    alpha = _alpha(method, alpha)
    expected = _expected_split(expected_split, len(variants))
    checks = _sensitivity(method, sensitivity)
    kind = None if values is None else MetricKind.MEAN
    check_metric_kind(kind, [(method, opts)] + checks)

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
    sums = None
    if values is not None:
        sums = as_sums(values, variants, data.visitors, data.conversions)
        check_routes(sums, [opts] + [o for _, o in checks], planned=plan is not None)

    assigned = list(data.visitors)
    if dilution is not None:
        dilution = as_dilution(dilution)
        check_dilution(dilution, variants, list(data.visitors), list(data.conversions))
        assigned = list(dilution.visitors)
    srm = SRMEngine.calculate_chi_squared(assigned, expected, alpha=SRM_ALPHA)
    comparisons = _run(method, opts, data, alpha, frame, sums)

    settings = comparisons[0].analysis_settings
    plan_check = None
    if plan is not None:
        plan_check = check_plan(
            plan,
            metric=metric,
            method=method,
            alpha=alpha,
            options=opts,
            variants=variants,
            expected_split=expected_split,
            sensitivity=[o for _, o in checks],
            visitors=sum(data.visitors),
        )
    settings = AnalysisSettings(
        **settings.model_dump(
            exclude={"srm_alpha", "expected_ratio", "sensitivity_methods", "plan_hash"}
        ),
        srm_alpha=SRM_ALPHA,
        expected_ratio=expected,
        sensitivity_methods=[m for m, _ in checks] or None,
        plan_hash=plan_check.plan_hash if plan_check else None,
    )
    flags = list(srm.risk_flags)
    for comparison in comparisons:
        flags += comparison.risk_flags
    if plan_check is not None:
        flags += [d.flag for d in plan_check.deviations if d.flag is not None]
    result = AnalysisResult(
        method=method,
        metric_kind=kind,
        arms=_arms(data, sums),
        srm=srm,
        comparisons=comparisons,
        risk_flags=ordered_flags(flags),
        analysis_settings=settings,
        plan_check=plan_check,
    )
    if checks:
        done = []
        for index, (check_method, check_opts) in enumerate(checks):
            check_data = data.model_copy(update={
                "alternative": getattr(check_opts, "alternative",
                                       AlternativeHypothesis.TWO_SIDED),
                "reduction_factor": getattr(check_opts, "reduction_factor", 1.0),
            })
            found = _run(check_method, check_opts, check_data, alpha, None, sums)
            rows = verdicts(result, found, index)
            done.append(SensitivityCheck(
                method=check_method, comparisons=found, verdicts=rows,
                agrees=all(v.agrees for v in rows),
                analysis_settings=found[0].analysis_settings,
            ))
        if not all(c.agrees for c in done):
            flags.append(RiskFlag.METHODS_DISAGREE)
        result = result.model_copy(
            update={"sensitivity": done, "risk_flags": ordered_flags(flags)}
        )
    if secondary or guardrails or metrics or metric_correction is not None or (
        metric_gate is not None
    ) or (plan is not None and plan.metrics):
        result = attach(result, secondary, guardrails, metrics, metric_correction, plan, metric,
                        metric_gate)
    if rope is not None or (plan is not None and plan.rope is not None):
        result = attach_rope(result, rope, plan)
    if exposure is not None:
        result = attach_exposure(result, exposure, plan)
    if dilution is not None:
        result = attach_dilution(result, dilution, plan)
    if recommend:
        result = result.model_copy(update={"recommendation": recommend_action(result)})
    return result


def _arms(data: ExperimentInput, sums: Optional[List[MeanSums]]) -> List[ArmSummary]:
    totals = [None] * len(data.visitors) if sums is None else [s.sum for s in sums]
    return [
        ArmSummary(label=label, visitors=n, conversions=x, rate=x / n, total=total,
                   mean=None if total is None else total / n)
        for label, n, x, total in zip(data.labels, data.visitors, data.conversions, totals)
    ]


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


def _sensitivity(
    method: AnalysisMethod,
    items: Optional[Sequence[Union[AnalysisMethod, str, MethodOptions]]],
) -> List[Tuple[AnalysisMethod, MethodOptions]]:
    """The sensitivity methods with their options, in order, after checking them."""
    if not items:
        return []
    if isinstance(items, (str, AnalysisMethod)) or not isinstance(items, Sequence):
        raise ValueError("sensitivity takes a list of method names or options models.")
    if method not in FIXED_HORIZON:
        raise ValueError(f"method {method.value!r} takes no sensitivity checks.")
    by_options = {cls: m for m, cls in OPTIONS_FOR.items()}
    out: List[Tuple[AnalysisMethod, MethodOptions]] = []
    for item in items:
        if isinstance(item, (str, AnalysisMethod)):
            check = AnalysisMethod(item)
            opts = None
        elif type(item) in by_options:
            check, opts = by_options[type(item)], item
        else:
            raise ValueError(
                f"sensitivity takes method names or options models, got {type(item).__name__}."
            )
        if check not in FIXED_HORIZON:
            raise ValueError(f"{check.value!r} cannot be a sensitivity check.")
        if check == method:
            raise ValueError(f"{check.value!r} is the primary method.")
        if any(check == m for m, _ in out):
            raise ValueError(f"{check.value!r} appears twice in sensitivity.")
        out.append((check, _options(check, opts)))
    return out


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

def _lift_prior(settings) -> Optional[Union[LiftPrior, MixtureLiftPrior]]:
    """The engine's lift prior from the options: a mixture when they carry scales."""
    if settings is None:
        return None
    if settings.scales is not None:
        return MixtureLiftPrior(scales=tuple(settings.scales), weights=tuple(settings.weights))
    return LiftPrior(mean_log_lift=settings.mean_log_lift, std_log_lift=settings.std_log_lift)


def _run(
    method: AnalysisMethod,
    opts: MethodOptions,
    data: ExperimentInput,
    alpha: Optional[float],
    frame: Optional[pd.DataFrame],
    sums: Optional[List[MeanSums]] = None,
) -> list:
    if sums is not None:
        return run_means(method, opts, sums, alpha, data.look_id,
                         _lift_prior(getattr(opts, "lift_prior", None)))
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
            lift_prior=_lift_prior(opts.lift_prior),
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
