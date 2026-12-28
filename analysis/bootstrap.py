from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from numpy.typing import NDArray


def holm_adjust(p_values: list[float]) -> list[float]:
    if any(not 0.0 <= value <= 1.0 for value in p_values):
        raise ValueError("p-values must be between zero and one")
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, (index, value) in enumerate(
        sorted(enumerate(p_values), key=lambda item: item[1]),
        start=1,
    ):
        running = max(running, min(1.0, (len(p_values) - rank + 1) * value))
        adjusted[index] = running
    return adjusted


PERFORMANCE_FAMILIES = {
    "original-mask": 27,
    "good_name-mask": 27,
    "semantic_mismatch_name-good_name": 27,
    "name_only-good_name": 27,
    "pair_level_shuffled_good_name-good_name": 9,
    "similar_but_wrong_name-good_name": 9,
}


FloatArray = NDArray[np.float64]
PairPredictions = dict[str, dict[str, tuple[bool, tuple[bool, ...]]]]
EffectKey = tuple[str, str, str, str, str]


def centered_bootstrap_p(draws: FloatArray, observed: float) -> float:
    if (
        draws.ndim != 1
        or draws.size == 0
        or not np.all(np.isfinite(draws))
        or not math.isfinite(observed)
    ):
        raise ValueError(
            "centered bootstrap requires finite, nonempty one-dimensional draws and a finite observed difference"
        )
    return float(np.mean(np.abs(draws - observed) >= abs(observed)))


def fixed_average(values: list[FloatArray]) -> FloatArray:
    if not values or len({value.shape for value in values}) != 1:
        raise ValueError("fixed average requires nonempty, equally shaped draws")
    return np.mean(np.stack(values), axis=0)


def scope_effects(
    cells: dict[tuple[str, str], PairPredictions],
    conditions: tuple[str, ...],
    metrics: tuple[str, ...],
    comparisons: tuple[tuple[str, str], ...],
    samples: int,
    seed: int,
) -> tuple[list[dict[str, object]], dict[EffectKey, FloatArray]]:
    points, cell_draws, counts = {}, {}, {}
    for index, (cell, pairs) in enumerate(sorted(cells.items())):
        observed, draws = metric_draws(pairs, conditions, metrics, samples, seed + index)
        for model in observed:
            key = (model, *cell)
            points[key], cell_draws[key], counts[key] = observed[model], draws[model], len(pairs)
    keys = sorted(points)
    if not keys:
        raise ValueError("fixed-scope analysis requires at least one cell")
    models = sorted({key[0] for key in keys})
    if set(keys) != {(model, *cell) for model in models for cell in cells}:
        raise ValueError("fixed scopes require the same models in every dataset-language")
    scopes = [("overall", "all", keys)]
    scopes += [("model", model, [key for key in keys if key[0] == model]) for model in models]
    scopes += [
        ("dataset_language", "/".join(cell), [key for key in keys if key[1:] == cell])
        for cell in sorted(cells)
    ]
    rows, distributions = [], {}
    for scope, level, selected in scopes:
        point = fixed_average([points[key] for key in selected])
        draws = fixed_average([cell_draws[key] for key in selected])
        for metric_index, metric in enumerate(metrics):
            for intervention, baseline in comparisons:
                left, right = conditions.index(intervention), conditions.index(baseline)
                values = draws[:, left, metric_index] - draws[:, right, metric_index]
                low, high = np.quantile(values, [0.025, 0.975])
                raw_p = centered_bootstrap_p(
                    values, float(point[left, metric_index] - point[right, metric_index])
                )
                distributions[(scope, level, metric, intervention, baseline)] = values
                rows.append(
                    {
                        "contrast": f"{intervention}-{baseline}",
                        "scope": scope,
                        "level": level,
                        "metric": metric,
                        "intervention_condition": intervention,
                        "baseline_condition": baseline,
                        "strata_n": len(selected),
                        "pair_count": sum(counts[key] for key in selected),
                        "unique_pair_count": sum(
                            len(cells[cell]) for cell in {key[1:] for key in selected}
                        ),
                        "intervention_value": float(point[left, metric_index]),
                        "baseline_value": float(point[right, metric_index]),
                        "difference": float(point[left, metric_index] - point[right, metric_index]),
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "bootstrap_p": raw_p,
                        "bootstrap_samples": samples,
                        "seed": seed,
                    }
                )
    return rows, distributions


def adjust_comparison_families(rows: list[dict[str, object]]) -> None:
    families = defaultdict(list)
    for row in rows:
        p = float(row["bootstrap_p"])
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"invalid bootstrap p-value: {row}")
        families[(row["intervention_condition"], row["baseline_condition"])].append(row)
    for (intervention, baseline), family in families.items():
        if len(family) != PERFORMANCE_FAMILIES[f"{intervention}-{baseline}"]:
            raise ValueError(f"unexpected family size: {intervention}-{baseline}: {len(family)}")
        adjusted = holm_adjust([float(row["bootstrap_p"]) for row in family])
        for row, value in zip(family, adjusted, strict=True):
            row.update(
                holm_p=value, inference_family=f"{intervention}-{baseline}", family_size=len(family)
            )


def metric_draws(
    pairs: PairPredictions,
    conditions: tuple[str, ...],
    metrics: tuple[str, ...],
    samples: int,
    seed: int,
) -> tuple[dict[str, FloatArray], dict[str, FloatArray]]:
    """Resample one dataset-language's pairs jointly across models/conditions."""
    if not pairs or samples <= 0 or not conditions or not metrics:
        raise ValueError(
            "joint pair bootstrap requires pairs, conditions, metrics and positive samples"
        )
    models = sorted({model for by_model in pairs.values() for model in by_model})
    patterns: Counter[tuple[bool, ...]] = Counter()
    for pair, by_model in sorted(pairs.items()):
        if sorted(by_model) != models:
            raise ValueError(
                f"pair={pair}: missing models; expected={models}, observed={sorted(by_model)}"
            )
        if len({entry[0] for entry in by_model.values()}) != 1:
            raise ValueError(f"pair={pair}: inconsistent expected label")
        for model, (label, predictions) in by_model.items():
            if (
                type(label) is not bool
                or len(predictions) != len(conditions)
                or any(type(prediction) is not bool for prediction in predictions)
            ):
                raise ValueError(f"pair={pair};model={model}: invalid binary condition vector")
        patterns[
            (
                by_model[models[0]][0],
                *(prediction for model in models for prediction in by_model[model][1]),
            )
        ] += 1
    ordered = sorted(patterns)
    counts = np.array([patterns[pattern] for pattern in ordered], dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = rng.multinomial(len(pairs), counts / len(pairs), size=samples)
    all_weights = np.vstack((counts, weights))
    pattern_values = np.array(ordered, dtype=np.bool_)
    expected = pattern_values[:, 0]
    observed, draws = {}, {}
    for index, model in enumerate(models):
        predicted = pattern_values[:, 1 + index * len(conditions) : 1 + (index + 1) * len(conditions)]
        tp = all_weights @ (expected[:, None] & predicted)
        fp = all_weights @ (~expected[:, None] & predicted)
        fn = all_weights @ (expected[:, None] & ~predicted)
        tn = all_weights @ (~expected[:, None] & ~predicted)
        quantities = {
            "recall": (tp, tp + fn),
            "precision": (tp, tp + fp),
            "f1": (2 * tp, 2 * tp + fp + fn),
            "fpr": (fp, fp + tn),
        }
        values = []
        for metric in metrics:
            numerator, denominator = quantities[metric]
            if np.any(denominator == 0):
                draw, condition = np.argwhere(denominator == 0)[0]
                raise ValueError(
                    f"{metric}: zero denominator; model={model}; condition={conditions[condition]}; draw={draw} (0=observed)"
                )
            values.append(numerator / denominator)
        stacked = np.stack(values, axis=-1)
        observed[model], draws[model] = stacked[0], stacked[1:]
    return observed, draws
