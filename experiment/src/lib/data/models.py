from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar


@dataclass(frozen=True)
class PromptRecord:
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    id: str
    task: str
    prompt_variant: str
    input: list[dict[str, str]]
    metadata: dict[str, Any]
    provenance: dict[str, Any]
    schema_version: str = field(default=SCHEMA_VERSION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "task": self.task,
            "prompt_variant": self.prompt_variant,
            "input": self.input,
            "metadata": self.metadata,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class MethodCodeRecord:
    index: int
    name: str
    code: str
    code_hash: str
    source_pair_id: str
    source_method_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MethodPairRecord:
    SCHEMA_VERSION: ClassVar[str] = "1.0"

    record_id: str
    pair_id: str
    dataset: str
    language: str
    condition: str
    expected_label: str
    methods: tuple[MethodCodeRecord, MethodCodeRecord]
    transformation: dict[str, Any]
    provenance: dict[str, Any]
    schema_version: str = field(default=SCHEMA_VERSION)

    def __post_init__(self) -> None:
        if len(self.methods) != 2:
            raise ValueError("method-pair record must contain exactly two methods")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "pair_id": self.pair_id,
            "dataset": self.dataset,
            "language": self.language,
            "condition": self.condition,
            "expected_label": self.expected_label,
            "methods": [item.to_dict() for item in self.methods],
            "transformation": self.transformation,
            "provenance": self.provenance,
        }
