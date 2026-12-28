from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import OriginalNamePair


def load_original_name_pairs(path: Path) -> tuple[list[OriginalNamePair], list[dict[str, str]]]:
    pairs: list[OriginalNamePair] = []
    errors: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        source = f"{path}:{line_number}"
        try:
            row: Any = json.loads(line)
            methods = row["methods"]
            pair_id = row["pair_id"]
            names = [method["name"] for method in methods]
            if row["condition"] != "original" or len(methods) != 2 or set(m["index"] for m in methods) != {0, 1}:
                raise ValueError("original record must contain method indices 0 and 1")
            if not isinstance(pair_id, str) or not pair_id or pair_id in seen:
                raise ValueError("pair_id must be unique and non-empty")
            if not all(isinstance(name, str) and name for name in names):
                raise ValueError("method names must be non-empty strings")
            dataset, language, _ = pair_id.split("/", 2)
            if row["expected_label"] not in {"Clone", "NonClone"}:
                raise ValueError("expected_label must be Clone or NonClone")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            errors.append({"error_category": "invalid_original_record", "operation": "parse_original_name_pair", "source": source, "pair_id": str(row.get("pair_id", "")) if isinstance(row, dict) else "", "message": str(exc)})
            continue
        seen.add(pair_id)
        by_index = {method["index"]: method["name"] for method in methods}
        pairs.append(OriginalNamePair(dataset, language, pair_id, row["expected_label"], by_index[0], by_index[1]))
    return pairs, errors


def build_original_name_pool(pairs: list[OriginalNamePair]) -> list[dict[str, object]]:
    names = sorted({name for pair in pairs for name in (pair.name1, pair.name2)})
    return [{"name": name} for name in names]
