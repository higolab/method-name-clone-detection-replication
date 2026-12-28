from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Mapping


DEFAULT_IGNORED_DIRS = frozenset({"mappings", "errors", "__pycache__", ".venv"})


@dataclass(frozen=True)
class SourceQuery:
    root: Path
    extensions: tuple[str, ...]
    include_extensionless: bool = False
    ignored_directories: frozenset[str] = DEFAULT_IGNORED_DIRS
    language: str | None = None
    stem_prefix: str | None = None


@dataclass(frozen=True)
class SourceFileRef:
    path: Path
    relative_path: Path
    language: str | None = None


@dataclass(frozen=True)
class SourceDocument:
    ref: SourceFileRef
    text: str
    sha256: str


class JsonlValidationError(ValueError):
    pass


def discover_source_files(query: SourceQuery) -> tuple[SourceFileRef, ...]:
    root = query.root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    def selected(path: Path) -> bool:
        relative = path.relative_to(root)
        if any(part in query.ignored_directories for part in relative.parts[:-1]):
            return False
        if query.stem_prefix is not None and not path.stem.startswith(query.stem_prefix):
            return False
        return path.suffix in query.extensions or (
            query.include_extensionless and path.suffix == ""
        )

    return tuple(
        SourceFileRef(path, path.relative_to(root), query.language)
        for path in sorted(path for path in root.rglob("*") if path.is_file() and selected(path))
    )


def read_source(ref: SourceFileRef) -> SourceDocument:
    with ref.path.open("r", encoding="utf-8", newline="") as stream:
        value = stream.read()
    return SourceDocument(ref, value, hashlib.sha256(value.encode("utf-8")).hexdigest())


def read_jsonl(
    path: Path,
    schema: Mapping[str, Any] | Path | None = None,
) -> Iterator[dict[str, Any]]:
    resolved_schema = _load_schema(schema)
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise JsonlValidationError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise JsonlValidationError(f"{path}:{line_number}: record must be an object")
            try:
                _validate(value, resolved_schema)
            except ValueError as exc:
                raise JsonlValidationError(f"{path}:{line_number}: {exc}") from exc
            identity_field = "id" if isinstance(value.get("id"), str) else "record_id"
            record_id = value.get(identity_field)
            if isinstance(record_id, str):
                if record_id in seen_ids:
                    raise JsonlValidationError(
                        f"{path}:{line_number}: duplicate {identity_field} {record_id!r}"
                    )
                seen_ids.add(record_id)
            yield value


def write_jsonl(
    path: Path,
    records: Iterable[Mapping[str, Any]],
    schema: Mapping[str, Any] | Path | None = None,
) -> None:
    resolved_schema = _load_schema(schema)
    materialized = [dict(item) for item in records]
    for index, record in enumerate(materialized, start=1):
        try:
            _validate(record, resolved_schema)
        except ValueError as exc:
            raise JsonlValidationError(f"{path}:{index}: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in materialized:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            stream.write("\n")


def _load_schema(schema: Mapping[str, Any] | Path | None) -> Mapping[str, Any] | None:
    if schema is None:
        return None
    if isinstance(schema, Path):
        return json.loads(schema.read_text(encoding="utf-8"))
    return schema


def _validate(value: Any, schema: Mapping[str, Any] | None, location: str = "record") -> None:
    if schema is None:
        return
    expected = schema.get("type")
    if expected is not None and not _matches_type(value, expected):
        raise ValueError(f"{location} must have type {expected}")
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"{location} must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{location} must be one of {schema['enum']!r}")
    if isinstance(value, str) and len(value) < int(schema.get("minLength", 0)):
        raise ValueError(f"{location} is shorter than minLength")
    if isinstance(value, str) and "pattern" in schema:
        if re.search(str(schema["pattern"]), value) is None:
            raise ValueError(f"{location} does not match pattern {schema['pattern']!r}")
    if isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)):
            raise ValueError(f"{location} has fewer than minItems")
        maximum = schema.get("maxItems")
        if maximum is not None and len(value) > int(maximum):
            raise ValueError(f"{location} has more than maxItems")
        for index, item in enumerate(value):
            _validate(item, schema.get("items"), f"{location}[{index}]")
    if isinstance(value, dict):
        for required in schema.get("required", ()):
            if required not in value:
                raise ValueError(f"{location} is missing required property {required!r}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extras = sorted(set(value) - set(properties))
            if extras:
                raise ValueError(f"{location} contains unexpected properties {extras!r}")
        for name, child_schema in properties.items():
            if name in value:
                _validate(value[name], child_schema, f"{location}.{name}")


def _matches_type(value: Any, expected: str | list[str]) -> bool:
    choices = [expected] if isinstance(expected, str) else expected
    checks = {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str),
        "integer": lambda: isinstance(value, int) and not isinstance(value, bool),
        "number": lambda: isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": lambda: isinstance(value, bool),
        "null": lambda: value is None,
    }
    return any(choice in checks and checks[choice]() for choice in choices)
