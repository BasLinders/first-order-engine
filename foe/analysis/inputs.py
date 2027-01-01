"""
The checks of ``analyze()``'s arguments: labels, options, sensitivity methods, level, split and
looks. Each returns the argument in the form the facade uses, or raises ValueError.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from foe.core.models import AnalysisMethod, ExperimentInput, MeanSums, SequentialDataPoint
from foe.core.models.methods import DEFAULT_ALPHA, FIXED_HORIZON
from foe.core.models.options import OPTIONS_FOR, MethodOptions

_SEQUENTIAL = (AnalysisMethod.SEQUENTIAL, AnalysisMethod.GROUP_SEQUENTIAL)
# Relative room for rounding between an arm's sums and those of its latest look.
_ROUNDING = 1e-9


def check_labels(variants: Sequence[str], n_arms: int) -> List[str]:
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


def check_options(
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


def check_sensitivity(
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
        out.append((check, check_options(check, opts)))
    return out


def check_alpha(method: AnalysisMethod, alpha: Optional[float]) -> Optional[float]:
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


def check_split(split: Optional[Sequence[float]], n_arms: int) -> List[float]:
    if split is None:
        return [1.0] * n_arms
    weights = [float(w) for w in split]
    if len(weights) != n_arms:
        raise ValueError(
            f"expected_split has {len(weights)} weights for {n_arms} variants.")
    if not all(w > 0 for w in weights):
        raise ValueError(f"expected_split weights must be positive; got {weights}.")
    return weights


def looks_frame(
    method: AnalysisMethod,
    looks: Optional[Sequence[SequentialDataPoint]],
    data: ExperimentInput,
    sums: Optional[Sequence[MeanSums]] = None,
) -> Optional[pd.DataFrame]:
    """The looks as the DataFrame of the sequential engines' test of rates, or with ``sums`` of
    their test of means, after checking them against the counts and sums; None for the other
    methods."""
    if method not in _SEQUENTIAL:
        if looks is not None:
            raise ValueError(f"method {method.value!r} takes no looks.")
        return None
    if not looks:
        raise ValueError(
            f"method {method.value!r} needs looks: cumulative counts per date.")
    points = [
        p if isinstance(
            p, SequentialDataPoint) else SequentialDataPoint.model_validate(p)
        for p in looks
    ]
    labels = list(data.labels)
    for p in points:
        if (p.sum is None) != (sums is None):
            raise ValueError(
                f"The look of {p.variant_name!r} on {p.date} has "
                + ("no sums; with values every look needs sum and sum_sq."
                   if p.sum is None else "sums; give the arms' values as well.")
            )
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
    if sums is not None:
        _check_latest_sums(latest, sums)
    frame = {
        "measurement_date": [p.date for p in points],
        "variant_name": [p.variant_name for p in points],
    }
    if sums is None:
        frame["visitors"] = [p.visitors for p in points]
        frame["conversions"] = [p.conversions for p in points]
    else:
        frame["units"] = [p.visitors for p in points]
        frame["sum"] = [p.sum for p in points]
        frame["sum_sq"] = [p.sum_sq for p in points]
    return pd.DataFrame(frame)


def _check_latest_sums(latest: Dict[str, SequentialDataPoint], sums: Sequence[MeanSums]) -> None:
    """Refuses values that differ from their arm's latest look, beyond rounding."""
    for arm in sums:
        last = latest[arm.label]
        for name in ("sum", "sum_sq", "negative_units"):
            seen, given = getattr(last, name), getattr(arm, name)
            # A sum can cancel to near 0 with refunds, so its room is on the scale of its terms.
            room = _ROUNDING * \
                math.sqrt(arm.units * arm.sum_sq) if name == "sum" else 0.0
            if not math.isclose(seen, given, rel_tol=_ROUNDING, abs_tol=room):
                raise ValueError(
                    f"The latest look of {arm.label!r} ({last.date}) has {name} {seen}, but its "
                    f"values have {given}."
                )


__all__ = ["check_alpha", "check_labels", "check_options", "check_sensitivity", "check_split",
           "looks_frame"]
