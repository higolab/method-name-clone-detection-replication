from __future__ import annotations

from collections import Counter
import math
import random
from typing import Any, Mapping, Sequence


class MismatchSelectionError(ValueError):
    """A protocol-defined inability to select a mismatch name."""


def cosine(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError("embedding dimensions differ")
    norm_a = math.sqrt(sum(value * value for value in vector_a))
    norm_b = math.sqrt(sum(value * value for value in vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("embedding vector has zero norm")
    return sum(a * b for a, b in zip(vector_a, vector_b, strict=True)) / (norm_a * norm_b)


def lower_quantile_cutoff(values: Sequence[float], fraction: float) -> float:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("bottom_fraction must be in (0, 1]")
    if not values:
        raise ValueError("candidate similarities are empty")
    ordered = sorted(values)
    index = math.floor((len(ordered) - 1) * fraction)
    return ordered[index]


def choose_semantic_mismatch_name(
    *,
    rng: random.Random,
    good_name: str,
    similarities: Mapping[str, float],
    usage_counts: Counter[str],
    max_name_uses: int,
    bottom_fraction: float = 0.25,
) -> tuple[str, dict[str, Any]]:
    candidates = sorted(
        ((name, score) for name, score in similarities.items() if name != good_name),
        key=lambda item: (item[1], item[0]),
    )
    if not candidates:
        raise MismatchSelectionError(f"no mismatch candidate for {good_name!r}")
    cutoff = lower_quantile_cutoff([score for _, score in candidates], bottom_fraction)
    bottom = [(name, score) for name, score in candidates if score <= cutoff]
    eligible = [(name, score) for name, score in bottom if usage_counts[name] < max_name_uses]
    if not eligible:
        raise MismatchSelectionError(
            f"no candidate for {good_name!r} satisfies the bottom-quantile and usage-cap protocol"
        )
    selected_name, selected_score = rng.choice(eligible)
    usage_counts[selected_name] += 1
    return selected_name, {
        "candidate_count": len(bottom),
        "eligible_count": len(eligible),
        "cutoff": cutoff,
        "similarity": selected_score,
    }
