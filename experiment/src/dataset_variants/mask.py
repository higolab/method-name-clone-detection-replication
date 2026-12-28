from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from lib.artifacts import AtomicDirectory, StepManifest, sha256_json, sha256_text
from lib.code import IdentifierKind, extract_method_pair, mask_identifiers, parse_methods
from lib.data import MethodCodeRecord, MethodPairRecord, read_jsonl, write_jsonl

from .original import ParseContext, SCHEMA_PATH, _code_error_category


@dataclass(frozen=True)
class MaskVariantResult:
    record_count: int
    error_count: int
    output_dir: Path


def build_mask_variant(
    original_dir: Path,
    output_dir: Path,
    *,
    replace: bool = False,
) -> MaskVariantResult:
    records_path = original_dir / "records.jsonl"
    manifest_path = original_dir / "manifest.json"
    original_text = records_path.read_text(encoding="utf-8")
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    dependency = str(manifest["content_hash"])
    original_records = list(read_jsonl(records_path, SCHEMA_PATH))
    masked_records: list[MethodPairRecord] = []
    errors: list[dict[str, Any]] = []
    strategies: Counter[str] = Counter()

    for value in original_records:
        parse_context_provenance: dict[str, str] = {}
        try:
            parse_context_provenance = _select_parse_context_provenance(value)
            masked = _mask_record(value, dependency, parse_context_provenance)
            masked_records.append(masked)
            strategies[masked.provenance["parse_strategy"]] += 1
        except Exception as exc:
            errors.append({
                "schema_version": "1.0",
                "record_id": str(value["record_id"]),
                "dataset": str(value["dataset"]),
                "language": str(value["language"]),
                "operation": "mask_method_pair",
                "error_category": _code_error_category(exc),
                "error_type": type(exc).__name__,
                "error": str(exc),
                **parse_context_provenance,
            })

    with AtomicDirectory(output_dir, replace=replace) as staging:
        output_records = staging / "records.jsonl"
        errors_path = staging / "errors.jsonl"
        write_jsonl(
            output_records,
            (record.to_dict() for record in masked_records),
            SCHEMA_PATH,
        )
        write_jsonl(errors_path, errors)
        records_text = output_records.read_text(encoding="utf-8")
        errors_text = errors_path.read_text(encoding="utf-8")
        output_manifest = StepManifest.create(
            step="dataset_variant_mask",
            configuration={
                "condition": "mask",
                "identifier_kinds": [IdentifierKind.METHOD.value],
                "original_dir": str(original_dir.resolve()),
            },
            inputs={
                "original/records.jsonl": original_text,
                "original/manifest.json": manifest_text,
            },
            outputs={
                "records.jsonl": records_text,
                "errors.jsonl": errors_text,
            },
            counts={
                "success": len(masked_records),
                "skip": 0,
                "error": len(errors),
            },
            strategies=strategies,
            dependencies={"original_manifest": dependency},
        )
        output_manifest.write(staging / "manifest.json")

    return MaskVariantResult(len(masked_records), len(errors), output_dir)


def _select_parse_context_provenance(value: dict[str, Any]) -> dict[str, str]:
    record_id = str(value["record_id"])
    provenance = value["provenance"]
    label = str(value["expected_label"])
    if label == "Clone":
        return {
            "parse_context": ParseContext(str(provenance["parse_context"])).value,
        }
    if label == "NonClone":
        return {
            "left_parse_context": ParseContext(
                str(provenance["left_parse_context"])
            ).value,
            "right_parse_context": ParseContext(
                str(provenance["right_parse_context"])
            ).value,
        }
    raise ValueError(
        f"unsupported expected_label for parse context provenance: "
        f"{record_id}: {label!r}"
    )


def _mask_record(
    value: dict[str, Any],
    dependency: str,
    parse_context_provenance: dict[str, str],
) -> MethodPairRecord:
    if value["condition"] != "original":
        raise ValueError(
            f"mask input must contain only original records: {value['record_id']}"
        )
    source = "\n\n".join(item["code"] for item in value["methods"]) + "\n"
    parsed = parse_methods(str(value["language"]), source, "rewrite")
    transformed = mask_identifiers(parsed, frozenset({IdentifierKind.METHOD}))
    pair = extract_method_pair(
        parse_methods(str(value["language"]), transformed.code, "rewrite")
    )
    names = [method.name for method in pair.methods]
    if names != ["method_0", "method_1"]:
        raise ValueError(
            f"{value['record_id']} method mask produced unexpected names: {names!r}"
        )
    methods = tuple(
        MethodCodeRecord(
            index=method.index,
            name=method.name,
            code=method.code,
            code_hash=sha256_text(method.code),
            source_pair_id=str(value["methods"][method.index]["source_pair_id"]),
            source_method_index=int(value["methods"][method.index]["source_method_index"]),
        )
        for method in pair.methods
    )
    prefix = f"{value['dataset']}/{value['language']}/"
    pair_id = str(value["pair_id"])
    if not pair_id.startswith(prefix):
        raise ValueError(f"pair_id does not match dataset/language: {pair_id}")
    suffix = pair_id[len(prefix):]
    return MethodPairRecord(
        record_id=f"{prefix}mask/{suffix}",
        pair_id=pair_id,
        dataset=str(value["dataset"]),
        language=str(value["language"]),
        condition="mask",
        expected_label=str(value["expected_label"]),
        methods=methods,
        transformation={
            "kind": "mask",
            "mappings": [
                {
                    "kind": item.kind.value,
                    "method_index": item.method_index,
                    "original": item.original,
                    "replacement": item.replacement,
                    "declaration_start": item.declaration_start,
                }
                for item in transformed.mappings
            ],
        },
        provenance={
            "upstream_record_id": str(value["record_id"]),
            "upstream_record_hash": sha256_json(value),
            "upstream_manifest_hash": dependency,
            "parse_strategy": pair.parse_strategy,
            **parse_context_provenance,
        },
    )
