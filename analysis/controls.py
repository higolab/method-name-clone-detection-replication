from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from bootstrap import adjust_comparison_families, scope_effects


@dataclass(frozen=True)
class Prediction:
    model: str
    dataset: str
    language: str
    pair_id: str
    condition: str
    expected: bool
    predicted: bool


Key = tuple[str, str, str, str]
MatchedPair = tuple[Prediction, Prediction]


def prediction_key(record: Prediction) -> Key:
    return record.model, record.dataset, record.language, record.pair_id


def _unique(records: list[Prediction], side: str) -> dict[Key, Prediction]:
    result: dict[Key, Prediction] = {}
    for record in records:
        key = prediction_key(record)
        if key in result:
            raise ValueError(f"duplicate {side} key: {key}")
        result[key] = record
    return result


def match_conditions(intervention: list[Prediction], baseline: list[Prediction]) -> list[MatchedPair]:
    left = _unique(intervention, "intervention")
    right = _unique(baseline, "baseline")
    missing_right = sorted(set(left) - set(right))
    missing_left = sorted(set(right) - set(left))
    if missing_right or missing_left:
        raise ValueError(
            "missing counterpart: "
            f"baseline_missing={len(missing_right)} intervention_missing={len(missing_left)}"
        )
    pairs = [(left[key], right[key]) for key in sorted(left)]
    for intervention_record, baseline_record in pairs:
        if intervention_record.expected != baseline_record.expected:
            raise ValueError(f"gold label mismatch: {prediction_key(intervention_record)}")
    return pairs


REQUIRED_CONDITIONS = {
    "name_only",
    "pair_level_shuffled_good_name",
    "similar_but_wrong_name",
    "good_name",
    "mask",
}

EXPERIMENTS = (
    ("name_only", ("good_name",), ("precision", "f1", "recall"), None, 0),
    ("pair_level_shuffled_good_name", ("good_name", "mask"), ("recall",), True, 200_000),
    ("similar_but_wrong_name", ("good_name", "mask"), ("specificity",), False, 300_000),
)


def analyze_control_effects(
    conditions: dict[str, list[Prediction]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, object]]:
    if set(conditions) != REQUIRED_CONDITIONS:
        raise ValueError("control effects require exactly the declared conditions")
    for condition, records in conditions.items():
        if not records or any(r.condition != condition for r in records):
            raise ValueError(f"empty or inconsistent condition group: {condition}")
    rows = []
    for intervention, baselines, metrics, gold, seed_offset in EXPERIMENTS:
        names = (intervention, *baselines)
        selected = {
            name: [r for r in conditions[name] if gold is None or r.expected == gold] for name in names
        }
        matched = [
            match_conditions(selected[intervention], selected[baseline]) for baseline in baselines
        ]
        vectors = {}
        for comparison_index, pairs in enumerate(matched):
            for left, right in pairs:
                key = (left.model, left.dataset, left.language, left.pair_id)
                if comparison_index == 0:
                    if key in vectors:
                        raise ValueError(f"duplicate matched control unit: {key}")
                    vectors[key] = (left.expected, [left.predicted, right.predicted])
                else:
                    vectors[key][1].append(right.predicted)
        cells = defaultdict(lambda: defaultdict(dict))
        for (model, dataset, language, pair), (expected, predictions) in vectors.items():
            cells[(dataset, language)][pair][model] = (expected, tuple(predictions))
        effects, _ = scope_effects(
            cells,
            names,
            tuple("fpr" if metric == "specificity" else metric for metric in metrics),
            ((intervention, "good_name"),),
            bootstrap_samples,
            seed + seed_offset,
        )
        for row in effects:
            if row["metric"] == "fpr":
                row.update(
                    metric="specificity",
                    intervention_value=1 - row["intervention_value"],
                    baseline_value=1 - row["baseline_value"],
                    difference=-row["difference"],
                    ci_low=-row["ci_high"],
                    ci_high=-row["ci_low"],
                )
            row["control"] = intervention
            row["target_class"] = "both" if gold is None else "Clone" if gold else "NonClone"

            def included(record, row=row):
                if row["scope"] == "model":
                    return record.model == row["level"]
                if row["scope"] == "dataset_language":
                    return f"{record.dataset}/{record.language}" == row["level"]
                return True

            row["intervention_input_count"] = sum(included(r) for r in conditions[intervention])
            row["baseline_input_count"] = sum(
                included(r) for r in conditions[row["baseline_condition"]]
            )
            row["intervention_class_exclusions"] = row["intervention_input_count"] - row["pair_count"]
            row["baseline_class_exclusions"] = row["baseline_input_count"] - row["pair_count"]
        rows.extend(effects)
    adjust_comparison_families(rows)
    return rows
