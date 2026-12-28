from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OriginalNamePair:
    dataset: str
    language: str
    pair_id: str
    expected_label: str
    name1: str
    name2: str
