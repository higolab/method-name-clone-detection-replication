from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from lib.artifacts import sha256_json, sha256_text

from .io import JsonlValidationError, read_jsonl


METHOD_PAIR_SCHEMA = (
    Path(__file__).resolve().parents[3] / "schemas" / "method-pair-record-v1.json"
)
ORIGINAL_SOURCE_ERROR_OPERATIONS = frozenset({
    "resolve_original_source",
    "read_original_source",
    "extract_source_metadata",
    "build_original_method_pair",
})


class CanonicalVariantError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        error_category: str = "mask_validation_error",
    ) -> None:
        super().__init__(message)
        self.error_category = error_category


@dataclass(frozen=True)
class CanonicalVariantRecords:
    records: list[dict[str, Any]]
    inputs: dict[str, str]
    manifest_hash: str


def read_complete_variant_records(
    variant_dir: Path,
    dataset: str,
    language: str,
    condition: str,
) -> CanonicalVariantRecords:
    records_path = variant_dir / "records.jsonl"
    errors_path = variant_dir / "errors.jsonl"
    manifest_path = variant_dir / "manifest.json"
    try:
        records_text = records_path.read_text(encoding="utf-8")
        errors_text = errors_path.read_text(encoding="utf-8")
        manifest_text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise CanonicalVariantError(
            f"cannot read canonical variant artifact: {variant_dir}",
            error_category="input_artifact_error",
        ) from exc
    manifest = _read_variant_manifest(
        manifest_path,
        manifest_text,
        records_text,
        errors_text,
        condition,
    )
    try:
        records = list(read_jsonl(records_path, METHOD_PAIR_SCHEMA))
        errors = list(read_jsonl(errors_path))
    except (OSError, UnicodeError, JsonlValidationError) as exc:
        raise CanonicalVariantError(
            f"cannot read canonical variant JSONL: {variant_dir}",
            error_category="input_artifact_error",
        ) from exc
    if manifest["counts"]["success"] != len(records):
        raise CanonicalVariantError(
            "variant manifest success count does not match records.jsonl: "
            f"{manifest['counts']['success']} != {len(records)}"
        )
    if manifest["counts"]["error"] != len(errors):
        raise CanonicalVariantError(
            "variant manifest errors row count does not match errors.jsonl: "
            f"{manifest['counts']['error']} != {len(errors)}"
        )
    _validate_variant_errors(errors, condition)
    _validate_variant_records(records, condition)
    selected = [
        record
        for record in records
        if record["dataset"] == dataset and record["language"] == language
    ]
    if not selected:
        raise CanonicalVariantError(
            "variant contains no records for requested dataset/language/condition: "
            f"{dataset}/{language}/{condition}"
        )
    return CanonicalVariantRecords(
        selected,
        {
            "variant/records.jsonl": records_text,
            "variant/errors.jsonl": errors_text,
            "variant/manifest.json": manifest_text,
        },
        str(manifest["content_hash"]),
    )


def _read_variant_manifest(
    path: Path,
    text: str,
    records_text: str,
    errors_text: str,
    condition: str,
) -> Mapping[str, Any]:
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CanonicalVariantError(
            f"variant manifest is invalid JSON: {path}",
            error_category="input_artifact_error",
        ) from exc
    if not isinstance(manifest, dict):
        raise CanonicalVariantError(f"variant manifest must be an object: {path}")
    if manifest.get("schema_version") != "1.0":
        raise CanonicalVariantError("variant manifest schema_version must be 1.0")
    content_hash = manifest.get("content_hash")
    if not isinstance(content_hash, str) or not content_hash:
        raise CanonicalVariantError("variant manifest content_hash must be a non-empty string")
    stable_names = (
        "schema_version",
        "step",
        "status",
        "configuration",
        "inputs",
        "outputs",
        "counts",
        "strategies",
        "dependencies",
    )
    if any(name not in manifest for name in stable_names):
        raise CanonicalVariantError("variant manifest is missing stable content-hash fields")
    if sha256_json({name: manifest[name] for name in stable_names}) != content_hash:
        raise CanonicalVariantError("variant manifest content hash does not match manifest fields")
    if manifest.get("status") != "complete":
        raise CanonicalVariantError("variant manifest status must be complete")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("condition") != condition:
        raise CanonicalVariantError("variant manifest condition does not match requested condition")
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise CanonicalVariantError("variant manifest counts must be an object")
    if any(type(counts.get(name)) is not int for name in ("success", "skip", "error")):
        raise CanonicalVariantError("variant manifest counts must contain integer success, skip, and error")
    if condition != "original" and counts["error"] != 0:
        raise CanonicalVariantError("variant manifest error count must be zero")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise CanonicalVariantError("variant manifest outputs must be an object")
    if outputs.get("records.jsonl") != sha256_text(records_text):
        raise CanonicalVariantError("variant manifest records.jsonl hash does not match input")
    if outputs.get("errors.jsonl") != sha256_text(errors_text):
        raise CanonicalVariantError("variant manifest errors.jsonl hash does not match input")
    return manifest


def _validate_variant_errors(errors: list[dict[str, Any]], condition: str) -> None:
    if not errors:
        return
    if condition != "original":
        raise CanonicalVariantError("variant errors.jsonl must be empty")
    invalid_operations = sorted({
        str(error.get("operation"))
        for error in errors
        if error.get("operation") not in ORIGINAL_SOURCE_ERROR_OPERATIONS
    })
    if invalid_operations:
        raise CanonicalVariantError(
            "original variant contains population generation errors: "
            + ", ".join(invalid_operations)
        )


def _validate_variant_records(records: list[dict[str, Any]], condition: str) -> None:
    _require_unique_ids((str(record["pair_id"]) for record in records), "variant pair IDs")
    for record in records:
        if record["condition"] != condition:
            raise CanonicalVariantError(
                "variant record condition does not match requested condition: "
                f"{record['record_id']}"
            )
        methods = record["methods"]
        if [method["index"] for method in methods] != [0, 1]:
            raise CanonicalVariantError(
                f"variant record methods must have indexes [0, 1]: {record['record_id']}"
            )
        method_names = [method["name"] for method in methods]
        if condition == "mask" and method_names != ["method_0", "method_1"]:
            raise CanonicalVariantError(
                "mask variant method names must be ['method_0', 'method_1']; "
                f"got {method_names!r}: {record['record_id']}"
            )
        for method in methods:
            if sha256_text(str(method["code"])) != method["code_hash"]:
                raise CanonicalVariantError(
                    f"variant method code hash does not match code: {record['record_id']}"
                )
            if not isinstance(method["source_pair_id"], str) or not method["source_pair_id"]:
                raise CanonicalVariantError(
                    f"variant method source_pair_id must be non-empty: {record['record_id']}"
                )
            if type(method["source_method_index"]) is not int or method["source_method_index"] not in {0, 1}:
                raise CanonicalVariantError(
                    "variant method source_method_index must be 0 or 1: "
                    f"{record['record_id']}"
                )
            if record["expected_label"] == "Clone" and (
                method["source_pair_id"] != record["pair_id"]
                or method["source_method_index"] != method["index"]
            ):
                raise CanonicalVariantError(
                    "Clone method provenance must match its record pair and method index: "
                    f"{record['record_id']}"
                )


def _require_unique_ids(ids: object, label: str) -> None:
    seen: set[str] = set()
    for identifier in ids:
        if identifier in seen:
            raise CanonicalVariantError(f"duplicate {label}: {identifier}")
        seen.add(identifier)
