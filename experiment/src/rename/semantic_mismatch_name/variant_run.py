from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from lib.artifacts import AtomicDirectory, StepManifest, sha256_json, sha256_text
from lib.code import CodeOperationError, parse_methods, rename_method
from lib.data import (
    CanonicalVariantError,
    MethodCodeRecord,
    MethodPairRecord,
    read_complete_variant_records,
    verify_transformed_population,
    write_jsonl,
)
from lib.error_reporting import exception_report

from .models import SemanticMismatchApplyConfig, SemanticMismatchRunResult
from .selection_artifacts import (
    SemanticMismatchSelectionError,
    read_complete_semantic_mismatch_selection,
)


METHOD_PAIR_SCHEMA = (
    Path(__file__).resolve().parents[3] / "schemas" / "method-pair-record-v1.json"
)


def run_semantic_mismatch_apply(
    config: SemanticMismatchApplyConfig,
) -> SemanticMismatchRunResult:
    validate_apply_config(config)
    with AtomicDirectory(config.output_dir, replace=config.replace) as staging:
        try:
            variant = read_complete_variant_records(
                config.mask_dir, config.dataset, config.language, "mask"
            )
        except CanonicalVariantError as exc:
            errors = [apply_stage_error(config, "read_complete_mask_variant", exc.error_category, exc)]
            write_apply_artifact(staging, apply_configuration(config), {}, {}, [], [], errors, {})
            return SemanticMismatchRunResult(0, len(errors), config.output_dir)
        try:
            selection = read_complete_semantic_mismatch_selection(
                config.selection_dir, config.dataset, config.language, config.embedding_model
            )
            selections = validate_selection_join(variant.records, selection.rows)
            validate_all_provenance_keys(variant.records, selections)
        except SemanticMismatchSelectionError as exc:
            errors = [apply_stage_error(
                config, "read_complete_semantic_mismatch_selection", "selection_input_validation_error", exc
            )]
            write_apply_artifact(
                staging,
                apply_configuration(config),
                variant.inputs,
                {"mask_manifest": variant.manifest_hash},
                [], [], errors, {},
            )
            return SemanticMismatchRunResult(0, len(errors), config.output_dir)

        renamed: list[MethodPairRecord] = []
        errors: list[dict[str, object]] = []
        for record in variant.records:
            try:
                methods: list[MethodCodeRecord] = []
                for method in record["methods"]:
                    method_index = method["index"]
                    source_pair_id = method["source_pair_id"]
                    source_method_index = method["source_method_index"]
                    method_id = f"{source_pair_id}::{source_method_index}"
                    replacement = selections[method_id]["semantic_mismatch_name"]
                    if not isinstance(replacement, str) or not replacement:
                        raise AssertionError(
                            f"validated semantic-mismatch replacement is invalid: {method_id}"
                        )
                    parsed_method = parse_methods(
                        config.language, str(method["code"]), "rewrite"
                    )
                    transformed = rename_method(parsed_method, replacement)
                    if len(transformed.mappings) != 1:
                        raise ValueError(
                            f"method rename must record exactly one mapping: {method_id}"
                        )
                    methods.append(MethodCodeRecord(
                        index=method_index,
                        name=replacement,
                        code=transformed.code,
                        code_hash=sha256_text(transformed.code),
                        source_pair_id=source_pair_id,
                        source_method_index=source_method_index,
                    ))
                renamed.append(semantic_mismatch_record(record, methods))
            except CodeOperationError as exc:
                errors.append(apply_pair_error(record, method_id, method_index, exc))
        verify_semantic_mismatch_population(variant.records, renamed, errors)
        write_apply_artifact(
            staging,
            apply_configuration(config),
            variant.inputs | selection.inputs,
            {
                "mask_manifest": variant.manifest_hash,
                "semantic_mismatch_selection_manifest": selection.manifest_hash,
            },
            renamed,
            mapping_rows(renamed, selections),
            errors,
            {"rename_method": sum(len(record.methods) for record in renamed)},
        )
        return SemanticMismatchRunResult(len(renamed), len(errors), config.output_dir)


def validate_apply_config(config: SemanticMismatchApplyConfig) -> None:
    if any(not isinstance(value, str) or not value for value in (
        config.dataset, config.language, config.embedding_model,
    )):
        raise ValueError("dataset, language, and embedding_model must be non-empty strings")
    if not all(isinstance(path, Path) for path in (
        config.mask_dir, config.selection_dir, config.output_dir,
    )):
        raise ValueError("mask_dir, selection_dir, and output_dir must be paths")
    if type(config.replace) is not bool:
        raise ValueError("replace must be a boolean")


def validate_selection_join(
    records: list[dict[str, Any]], rows: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    expected_ids: list[str] = []
    for record in records:
        if record["expected_label"] != "Clone":
            continue
        for method in record["methods"]:
            expected_ids.append(f"{method['source_pair_id']}::{method['source_method_index']}")
    if len(set(expected_ids)) != len(expected_ids):
        raise SemanticMismatchSelectionError("duplicate canonical Clone method ID")
    selected = {str(row["method_id"]): row for row in rows}
    if set(selected) != set(expected_ids):
        raise SemanticMismatchSelectionError(
            "semantic-mismatch selection IDs do not match canonical Clone methods: "
            f"missing={sorted(set(expected_ids) - set(selected))}, extra={sorted(set(selected) - set(expected_ids))}"
        )
    return selected


def validate_all_provenance_keys(
    records: list[dict[str, Any]], selections: Mapping[str, Mapping[str, object]],
) -> None:
    for record in records:
        for method in record["methods"]:
            method_id = f"{method['source_pair_id']}::{method['source_method_index']}"
            if method_id not in selections:
                raise SemanticMismatchSelectionError(
                    f"missing semantic-mismatch selection for provenance key: {method_id}"
                )


def verify_semantic_mismatch_population(
    inputs: list[dict[str, Any]],
    successes: list[MethodPairRecord],
    pair_errors: list[dict[str, object]],
) -> None:
    verify_transformed_population(
        inputs,
        successes,
        pair_errors,
        pair_error_operation="apply_semantic_mismatch_name_pair",
        pair_id_of=lambda record: record.pair_id,
        verify_success=verify_successful_record,
    )


def verify_successful_record(expected: Mapping[str, Any], actual: object) -> None:
    if not isinstance(actual, MethodPairRecord):
        raise TypeError("semantic-mismatch successful record must be a MethodPairRecord")
    if actual.expected_label != expected["expected_label"]:
        raise ValueError(f"expected_label changed for pair ID: {actual.pair_id}")
    expected_methods = expected["methods"]
    if len(actual.methods) != len(expected_methods):
        raise ValueError(f"method count changed for pair ID: {actual.pair_id}")
    for expected_method, actual_method in zip(expected_methods, actual.methods, strict=True):
        if actual_method.index != expected_method["index"]:
            raise ValueError(f"method order changed for pair ID: {actual.pair_id}")
        if (
            actual_method.source_pair_id != expected_method["source_pair_id"]
            or actual_method.source_method_index != expected_method["source_method_index"]
        ):
            raise ValueError(f"method provenance changed for pair ID: {actual.pair_id}")


def apply_configuration(config: SemanticMismatchApplyConfig) -> dict[str, object]:
    return {
        "dataset": config.dataset,
        "language": config.language,
        "condition": "semantic_mismatch_name",
        "embedding_model": config.embedding_model,
        "mask_dir": str(config.mask_dir.resolve()),
        "selection_dir": str(config.selection_dir.resolve()),
    }


def write_apply_artifact(
    staging: Path,
    configuration: dict[str, object],
    inputs: Mapping[str, str],
    dependencies: Mapping[str, str],
    records: list[MethodPairRecord],
    mappings: list[dict[str, object]],
    errors: list[dict[str, object]],
    strategies: Mapping[str, int],
) -> None:
    language = configuration["language"]
    if not isinstance(language, str):
        raise TypeError("semantic-mismatch artifact language must be a string")
    records_path = staging / "records.jsonl"
    mappings_path = staging / "mappings" / f"{language}.jsonl"
    errors_path = staging / "errors.jsonl"
    write_jsonl(records_path, (record.to_dict() for record in records), METHOD_PAIR_SCHEMA)
    write_jsonl(mappings_path, mappings)
    write_jsonl(errors_path, errors)
    StepManifest.create(
        step="dataset_variant_semantic_mismatch_name",
        configuration=configuration,
        inputs=inputs,
        outputs={
            "records.jsonl": records_path.read_text(encoding="utf-8"),
            f"mappings/{language}.jsonl": mappings_path.read_text(encoding="utf-8"),
            "errors.jsonl": errors_path.read_text(encoding="utf-8"),
        },
        counts={"success": len(records), "skip": 0, "error": len(errors)},
        strategies=strategies,
        dependencies=dependencies,
    ).write(staging / "manifest.json")


def mapping_rows(
    records: list[MethodPairRecord], selections: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    mappings = []
    for record in records:
        renames = []
        for method in record.methods:
            method_id = f"{method.source_pair_id}::{method.source_method_index}"
            selection = selections[method_id]
            good_name = selection["good_name"]
            if not isinstance(good_name, str):
                raise AssertionError("validated selection good_name must be a string")
            renames.append({
                "masked": f"method_{method.index}",
                "good_name": good_name,
                "semantic_mismatch_name": method.name,
            })
        mappings.append({
            "source_id": record.pair_id,
            "source_path": record.record_id,
            "renames": renames,
        })
    return mappings


def apply_stage_error(
    config: SemanticMismatchApplyConfig, operation: str, category: str, exc: Exception,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "record_id": f"{config.dataset}/{config.language}/semantic_mismatch_name",
        "dataset": config.dataset,
        "language": config.language,
        "operation": operation,
        "error_category": category,
        **exception_report(exc),
    }


def apply_pair_error(
    record: Mapping[str, object],
    method_id: str,
    method_index: int,
    exc: CodeOperationError,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "record_id": record["record_id"],
        "pair_id": record["pair_id"],
        "dataset": record["dataset"],
        "language": record["language"],
        "method_id": method_id,
        "method_index": method_index,
        "operation": "apply_semantic_mismatch_name_pair",
        "error_category": exc.error_category,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def semantic_mismatch_record(
    record: dict[str, Any], methods: list[MethodCodeRecord],
) -> MethodPairRecord:
    if len(methods) != 2:
        raise AssertionError("validated canonical pair must contain two renamed methods")
    dataset = str(record["dataset"])
    language = str(record["language"])
    pair_id = str(record["pair_id"])
    prefix = f"{dataset}/{language}/"
    if not pair_id.startswith(prefix):
        raise ValueError(f"pair_id does not match dataset/language: {pair_id}")
    return MethodPairRecord(
        record_id=f"{prefix}semantic_mismatch_name/{pair_id[len(prefix):]}",
        pair_id=pair_id,
        dataset=dataset,
        language=language,
        condition="semantic_mismatch_name",
        expected_label=str(record["expected_label"]),
        methods=(methods[0], methods[1]),
        transformation={
            "kind": "semantic_mismatch_name",
            "operation": "rename_method",
            "mappings": [
                {
                    "method_index": method.index,
                    "masked": str(record["methods"][method.index]["name"]),
                    "semantic_mismatch_name": method.name,
                }
                for method in methods
            ],
        },
        provenance={
            "upstream_record_id": str(record["record_id"]),
            "upstream_record_hash": sha256_json(record),
        },
    )
