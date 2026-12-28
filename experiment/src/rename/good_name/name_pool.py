from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable


def build_name_pool(method_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(method_rows)
    counts = Counter(str(row["good_name"]) for row in rows)
    method_ids: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        method_ids[str(row["good_name"])].append(str(row["method_id"]))
    return [
        {"name": name, "count": counts[name], "method_ids": sorted(method_ids[name])}
        for name in sorted(counts)
    ]
