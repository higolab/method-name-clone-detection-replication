from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisIssue:
    issue_type: str
    message: str
    source: str
    error_type: str = "ValidationError"


@dataclass(frozen=True)
class MaskPair:
    pair_id: str
    dataset: str
    language: str
    expected: bool
    methods: tuple[str, str]
    input_hash: str
    source: str


@dataclass(frozen=True)
class PairTsed:
    pair_id: str
    dataset: str
    language: str
    expected: bool
    input_hash: str
    parse_strategy: str
    tsed: float
