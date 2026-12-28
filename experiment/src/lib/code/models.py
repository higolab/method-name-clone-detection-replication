from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from tree_sitter import Node


class IdentifierKind(str, Enum):
    METHOD = "method"
    PARAMETER = "parameter"
    LOCAL_VARIABLE = "local_variable"


class SourceForm(str, Enum):
    FILE = "file"
    METHODS = "methods"


class CodeOperationError(ValueError):
    def __init__(self, error_category: str, message: str) -> None:
        super().__init__(message)
        self.error_category = error_category


@dataclass(frozen=True)
class SourceWrapper:
    prefix: str
    suffix: str


@dataclass(frozen=True)
class ParseResult:
    language: str
    source: str
    strategy: str
    error_count: int
    root: Node
    source_start: int
    source_end: int
    profile: str
    source_form: SourceForm

    def contains(self, node: Node) -> bool:
        return self.source_start <= node.start_byte and node.end_byte <= self.source_end

    def source_span(self, node: Node) -> tuple[int, int]:
        return (
            node.start_byte - self.source_start,
            node.end_byte - self.source_start,
        )


@dataclass(frozen=True)
class MethodFragment:
    index: int
    name: str
    start: int
    end: int
    code: str


@dataclass(frozen=True)
class MethodPair:
    language: str
    source: str
    methods: tuple[MethodFragment, MethodFragment]
    parse_strategy: str


@dataclass(frozen=True)
class IdentifierMapping:
    kind: IdentifierKind
    method_index: int
    original: str
    replacement: str
    declaration_start: int


@dataclass(frozen=True)
class TransformResult:
    code: str
    mappings: tuple[IdentifierMapping, ...]
    parse_strategy: str
    before_hash: str
    after_hash: str
    verified: bool


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    text: str
