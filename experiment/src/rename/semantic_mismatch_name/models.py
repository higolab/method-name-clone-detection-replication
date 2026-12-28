from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SemanticMismatchSelectionConfig:
    dataset: str
    language: str
    embedding_model: str
    name_pool_dir: Path
    output_dir: Path
    seed: int = 0
    bottom_fraction: float = 0.25
    max_name_uses: int | None = None
    replace: bool = False


@dataclass(frozen=True)
class SemanticMismatchApplyConfig:
    dataset: str
    language: str
    embedding_model: str
    mask_dir: Path
    selection_dir: Path
    output_dir: Path
    replace: bool = False


@dataclass(frozen=True)
class SemanticMismatchRunResult:
    success_count: int
    error_count: int
    output_dir: Path
