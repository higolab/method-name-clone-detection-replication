from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from bootstrap import (
    adjust_comparison_families,
    centered_bootstrap_p,
    holm_adjust,
    scope_effects,
)

ORIGINAL = "original"
GOOD = "good_name"
BAD = "semantic_mismatch_name"
MASKED = "mask"
CONDITIONS = (ORIGINAL, GOOD, BAD, MASKED)


TRANSITION_COMPARISONS = (
    ("original_vs_mask", ORIGINAL, MASKED),
    ("good_vs_mask", GOOD, MASKED),
    ("bad_vs_good", BAD, GOOD),
)


@dataclass(frozen=True)
class QuadPrediction:
    model: str
    dataset: str
    language: str
    prompt: str
    item_id: str
    expected: bool
    predictions: dict[str, bool]


@dataclass(frozen=True)
class StratumSummary:
    model: str
    dataset: str
    language: str
    prompt: str
    item_n: int
    condition_counts: dict[str, dict[str, int]]
    condition_metrics: dict[str, dict[str, float]]


def display_language(language: str) -> str:
    return {"cs": "csharp", "py": "python"}.get(language, language)


def f1_from_counts(counts: dict[str, int]) -> float:
    precision = safe_divide(counts["tp"], counts["tp"] + counts["fp"])
    recall = safe_divide(counts["tp"], counts["tp"] + counts["fn"])
    return safe_divide(2 * precision * recall, precision + recall)


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def percentile(sorted_values: list[float], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def summarize_strata(quads: list[QuadPrediction]) -> list[StratumSummary]:
    grouped: dict[tuple[str, str, str, str], list[QuadPrediction]] = defaultdict(list)
    for item in quads:
        grouped[(item.model, item.dataset, item.language, item.prompt)].append(item)
    return [summarize_stratum(key, items) for key, items in sorted(grouped.items())]


def prediction_cells(quads: list[QuadPrediction]):
    if len({quad.prompt for quad in quads}) != 1:
        raise ValueError("fixed paper analysis requires exactly one declared prompt")
    cells = defaultdict(lambda: defaultdict(dict))
    for quad in quads:
        by_model = cells[(quad.dataset, quad.language)][quad.item_id]
        if quad.model in by_model:
            raise ValueError(f"duplicate model-pair: {quad.model};{quad.item_id}")
        by_model[quad.model] = (quad.expected, tuple(quad.predictions[c] for c in CONDITIONS))
    return cells


def fixed_performance_rows(quads: list[QuadPrediction], samples: int, seed: int):
    cells = prediction_cells(quads)
    comparisons = ((ORIGINAL, MASKED), (GOOD, MASKED), (BAD, GOOD))
    rows, draws = scope_effects(
        cells, CONDITIONS, ("recall", "precision", "f1"), comparisons, samples, seed
    )
    adjust_comparison_families(rows)
    lookup = {
        (r["scope"], r["level"], r["metric"], r["intervention_condition"], r["baseline_condition"]): r
        for r in rows
    }
    original_key = ("overall", "all", "f1", ORIGINAL, MASKED)
    aligned_key = ("overall", "all", "f1", GOOD, MASKED)
    denominator, numerator = draws[original_key], draws[aligned_key]
    valid = denominator > 0
    if not np.all(np.isfinite(denominator)) or not np.all(np.isfinite(numerator)):
        raise ValueError("nonfinite gap-ratio component")
    point_denominator = lookup[original_key]["difference"]
    if point_denominator <= 0 or not np.any(valid):
        raise ValueError("gap ratio requires a positive observed denominator and valid replicates")
    ratios = numerator[valid] / denominator[valid]
    low, high = np.quantile(ratios, [0.025, 0.975])
    ratio = {
        "recovery_ratio": lookup[aligned_key]["difference"] / point_denominator,
        "ci_low": float(low),
        "ci_high": float(high),
        "requested_bootstrap_draws": samples,
        "valid_bootstrap_draws": int(np.sum(valid)),
        "invalid_bootstrap_draws": int(np.sum(~valid)),
        "invalid_reason": "nonpositive_original_mask_denominator",
        "estimator": "fixed_cells_joint_pair_bootstrap",
    }
    models = sorted({quad.model for quad in quads})
    interactions = []
    for left, right in combinations(models, 2):
        left_key = ("model", left, "f1", GOOD, MASKED)
        right_key = ("model", right, "f1", GOOD, MASKED)
        distribution = draws[left_key] - draws[right_key]
        low, high = np.quantile(distribution, [0.025, 0.975])
        interactions.append(
            {
                "contrast": f"{GOOD}-{MASKED}",
                "model_left": left,
                "model_right": right,
                "model_left_effect": lookup[left_key]["difference"],
                "model_right_effect": lookup[right_key]["difference"],
                "difference_in_effect": lookup[left_key]["difference"]
                - lookup[right_key]["difference"],
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_p": centered_bootstrap_p(
                    distribution,
                    float(lookup[left_key]["difference"] - lookup[right_key]["difference"]),
                ),
                "holm_p": 0.0,
            }
        )
    for row, adjusted in zip(
        interactions, holm_adjust([r["bootstrap_p"] for r in interactions]), strict=True
    ):
        row["holm_p"] = adjusted
    return rows, ratio, interactions


def summarize_stratum(key: tuple[str, str, str, str], items: list[QuadPrediction]) -> StratumSummary:
    model, dataset, language, prompt = key
    counts = {condition: zero_counts() for condition in CONDITIONS}
    for item in items:
        for condition in CONDITIONS:
            add_count(counts[condition], item.expected, item.predictions[condition])
    metrics = {condition: metrics_from_counts(counts[condition]) for condition in CONDITIONS}
    return StratumSummary(model, dataset, language, prompt, len(items), counts, metrics)


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    precision = safe_divide(counts["tp"], counts["tp"] + counts["fp"])
    recall = safe_divide(counts["tp"], counts["tp"] + counts["fn"])
    fpr = safe_divide(counts["fp"], counts["fp"] + counts["tn"])
    return {
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f1_from_counts(counts),
    }


def zero_counts() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def add_count(counts: dict[str, int], expected: bool, predicted: bool) -> None:
    if expected and predicted:
        counts["tp"] += 1
    elif predicted:
        counts["fp"] += 1
    elif expected:
        counts["fn"] += 1
    else:
        counts["tn"] += 1


def condition_transition_rows(
    quads: list[QuadPrediction],
    comparisons=TRANSITION_COMPARISONS,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, str, str], Counter[str]] = defaultdict(Counter)
    for item in quads:
        gold_label = "Clone" if item.expected else "NonClone"
        for comparison, condition, baseline in comparisons:
            condition_correct = item.predictions[condition] == item.expected
            baseline_correct = item.predictions[baseline] == item.expected
            transition = (
                "both_correct"
                if condition_correct and baseline_correct
                else "improved"
                if condition_correct
                else "worsened"
                if baseline_correct
                else "both_incorrect"
            )
            grouped[
                (
                    item.model,
                    item.dataset,
                    item.language,
                    item.prompt,
                    comparison,
                    gold_label,
                )
            ][transition] += 1

    rows: list[dict[str, object]] = []
    for key, counts in sorted(grouped.items()):
        model, dataset, language, prompt, comparison, gold_label = key
        pair_count = sum(counts.values())
        difference = safe_divide(counts["improved"] - counts["worsened"], pair_count)
        row: dict[str, object] = {
            "model": model,
            "dataset": dataset,
            "language": language,
            "prompt": prompt,
            "comparison": comparison,
            "gold_label": gold_label,
            "metric": "recall" if gold_label == "Clone" else "specificity",
            "pair_count": pair_count,
            "both_correct": counts["both_correct"],
            "improved": counts["improved"],
            "worsened": counts["worsened"],
            "both_incorrect": counts["both_incorrect"],
            "discordant": counts["improved"] + counts["worsened"],
            "metric_difference": difference,
        }
        rows.append(row)
    return rows


def stratum_condition_performance_rows(
    strata: list[StratumSummary],
) -> list[dict[str, object]]:
    rows = []
    for stratum in strata:
        mask_f1 = stratum.condition_metrics[MASKED]["f1"]
        for condition in CONDITIONS:
            counts = stratum.condition_counts[condition]
            metrics = stratum.condition_metrics[condition]
            rows.append(
                {
                    "model": stratum.model,
                    "dataset": stratum.dataset,
                    "language": stratum.language,
                    "prompt": stratum.prompt,
                    "condition": condition,
                    "item_count": stratum.item_n,
                    "tp": counts["tp"],
                    "fp": counts["fp"],
                    "tn": counts["tn"],
                    "fn": counts["fn"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "fpr": safe_divide(counts["fp"], counts["fp"] + counts["tn"]),
                    "f1": metrics["f1"],
                    "delta_f1_from_mask": metrics["f1"] - mask_f1,
                }
            )
    return rows
