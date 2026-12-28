from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pair_characteristics.models import AnalysisIssue, MaskPair


SUPPORTED_LANGUAGES = frozenset({"c", "cs", "java", "py"})


def load_mask_pairs(
    path: Path,
) -> tuple[list[MaskPair], list[AnalysisIssue], int]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        return [], [AnalysisIssue("input_read_error", str(error), str(path), type(error).__name__)], 0

    rows: dict[str, MaskPair] = {}
    invalid_pair_ids: set[str] = set()
    issues: list[AnalysisIssue] = []
    nonblank = 0
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        nonblank += 1
        source = f"{path}:{line_number}"
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            issues.append(
                AnalysisIssue("invalid_json", str(error), source, type(error).__name__)
            )
            continue
        pair, issue = _mask_pair(value, source, hashlib.sha256(line.encode("utf-8")).hexdigest())
        if issue is not None:
            issues.append(issue)
            continue
        assert pair is not None
        if pair.pair_id in rows or pair.pair_id in invalid_pair_ids:
            rows.pop(pair.pair_id, None)
            invalid_pair_ids.add(pair.pair_id)
            issues.append(
                AnalysisIssue(
                    "duplicate_pair_id",
                    f"pair_id appears more than once: {pair.pair_id}",
                    source,
                )
            )
            continue
        rows[pair.pair_id] = pair
    return sorted(rows.values(), key=lambda row: row.pair_id), issues, nonblank


def _mask_pair(
    value: object,
    source: str,
    input_hash: str,
) -> tuple[MaskPair | None, AnalysisIssue | None]:
    if not isinstance(value, dict):
        return None, AnalysisIssue("invalid_record", "row must be an object", source)
    condition = value.get("condition")
    dataset = value.get("dataset")
    language = value.get("language")
    expected_label = value.get("expected_label")
    pair_id = value.get("pair_id")
    if condition != "mask":
        return None, AnalysisIssue("invalid_condition", "condition must be mask", source)
    if not isinstance(dataset, str) or not dataset:
        return None, AnalysisIssue("invalid_dataset", "dataset must be a non-empty string", source)
    if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
        return None, AnalysisIssue("invalid_language", f"unsupported language: {language!r}", source)
    if expected_label not in {"Clone", "NonClone"}:
        return None, AnalysisIssue(
            "invalid_gold_label",
            "expected_label must be Clone or NonClone",
            source,
        )
    if not isinstance(pair_id, str) or not pair_id:
        return None, AnalysisIssue("invalid_pair_id", "pair_id must be a non-empty string", source)
    expected_prefix = f"{dataset}/{language}/"
    expected_label_prefix = "Clone" if expected_label == "Clone" else "NonClone"
    if not pair_id.startswith(expected_prefix + expected_label_prefix):
        return None, AnalysisIssue(
            "invalid_pair_id",
            f"pair_id does not match dataset, language, and gold label: {pair_id}",
            source,
        )
    methods = value.get("methods")
    if not isinstance(methods, list) or len(methods) != 2 or not all(
        isinstance(method, dict) for method in methods
    ):
        return None, AnalysisIssue(
            "method_cardinality_error",
            "methods must contain exactly two method objects",
            source,
        )
    by_index: dict[int, str] = {}
    for method in methods:
        assert isinstance(method, dict)
        index = method.get("index")
        code = method.get("code")
        if index not in {0, 1} or not isinstance(code, str) or not code:
            return None, AnalysisIssue(
                "method_cardinality_error",
                "method indices 0 and 1 must each have non-empty code",
                source,
            )
        assert isinstance(index, int)
        if index in by_index:
            return None, AnalysisIssue(
                "method_cardinality_error",
                f"duplicate method index: {index}",
                source,
            )
        by_index[index] = code
    if set(by_index) != {0, 1}:
        return None, AnalysisIssue(
            "method_cardinality_error",
            "method indices must be exactly 0 and 1",
            source,
        )
    return (
        MaskPair(
            pair_id,
            dataset,
            language,
            expected_label == "Clone",
            (by_index[0], by_index[1]),
            input_hash,
            source,
        ),
        None,
    )
