from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.artifacts import AtomicDirectory, StepManifest, sha256_json, sha256_text
from lib.code import CodeOperationError, parse_methods, rename_method
from lib.data import (
    CanonicalVariantError, JsonlValidationError, MethodCodeRecord, MethodPairRecord,
    read_complete_variant_records, verify_transformed_population, write_jsonl,
)
from lib.error_reporting import exception_report

from .results import GoodNameResultError, ResolvedGoodNameResults, resolve_good_name_results


METHOD_PAIR_SCHEMA = (
    Path(__file__).resolve().parents[3] / "schemas" / "method-pair-record-v1.json"
)


@dataclass(frozen=True)
class GoodNameRunConfig:
    dataset: str
    language: str
    mask_dir: Path
    results_path: Path
    output_dir: Path
    replace: bool = False


@dataclass(frozen=True)
class GoodNameRunResult:
    success_count: int
    error_count: int
    output_dir: Path


def run_good_name_variant(config: GoodNameRunConfig) -> GoodNameRunResult:
    with AtomicDirectory(config.output_dir, replace=config.replace) as staging:
        try:
            variant = read_complete_variant_records(
                config.mask_dir, config.dataset, config.language, "mask"
            )
        except CanonicalVariantError as exc:
            errors = [_stage_error(config, "read_complete_mask_variant", exc.error_category, exc)]
            _write_good_name_artifact(
                staging, _base_configuration(config), {}, {}, [], [], [], errors, {}
            )
            return GoodNameRunResult(0, len(errors), config.output_dir)

        inputs = dict(variant.inputs)
        try:
            results_text = config.results_path.read_text(encoding="utf-8")
            inputs["method_naming/results.jsonl"] = results_text
        except (OSError, UnicodeError) as exc:
            errors = [_stage_error(config, "resolve_good_name_results", "input_artifact_error", exc)]
            _write_good_name_artifact(
                staging,
                _base_configuration(config),
                inputs,
                {"mask_manifest": variant.manifest_hash},
                [],
                [],
                [],
                errors,
                {},
            )
            return GoodNameRunResult(0, len(errors), config.output_dir)

        try:
            results = resolve_good_name_results(
                variant.records,
                config.dataset,
                config.language,
                variant.manifest_hash,
                config.results_path,
            )
        except GoodNameResultError as exc:
            errors = [_stage_error(config, "resolve_good_name_results", "result_join_error", exc)]
            _write_good_name_artifact(
                staging,
                _base_configuration(config),
                inputs,
                {"mask_manifest": variant.manifest_hash},
                [],
                [],
                [],
                errors,
                {},
            )
            return GoodNameRunResult(0, len(errors), config.output_dir)
        except (OSError, UnicodeError, JsonlValidationError) as exc:
            errors = [_stage_error(config, "resolve_good_name_results", "input_artifact_error", exc)]
            _write_good_name_artifact(
                staging,
                _base_configuration(config),
                inputs,
                {"mask_manifest": variant.manifest_hash},
                [],
                [],
                [],
                errors,
                {},
            )
            return GoodNameRunResult(0, len(errors), config.output_dir)

        provenance_errors = _missing_provenance_errors(config, variant.records, results.names)
        if provenance_errors:
            _write_good_name_artifact(
                staging,
                _base_configuration(config),
                inputs,
                {"mask_manifest": variant.manifest_hash},
                [],
                [],
                [],
                provenance_errors,
                {},
            )
            return GoodNameRunResult(0, len(provenance_errors), config.output_dir)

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
                    replacement = results.names[method_id]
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
                renamed.append(_good_name_record(record, methods))
            except CodeOperationError as exc:
                errors.append(_pair_error(record, method_id, method_index, exc))

        _verify_good_name_population(variant.records, renamed, errors)

        _write_good_name_artifact(
            staging,
            {
                **_base_configuration(config),
                "model_name": results.model_name,
                "model_path": results.model_path,
            },
            inputs,
            {"mask_manifest": variant.manifest_hash},
            renamed,
            _method_name_rows(results),
            _mapping_rows(renamed),
            errors,
            {"rename_method": sum(len(record.methods) for record in renamed)},
        )
        return GoodNameRunResult(len(renamed), len(errors), config.output_dir)


def _missing_provenance_errors(
    config: GoodNameRunConfig,
    records: list[dict[str, Any]],
    names: dict[str, str],
) -> list[dict[str, object]]:
    errors = []
    for record in records:
        for method in record["methods"]:
            method_id = f"{method['source_pair_id']}::{method['source_method_index']}"
            if method_id not in names:
                errors.append(
                    {
                        "schema_version": "1.0",
                        "record_id": record["record_id"],
                        "pair_id": record["pair_id"],
                        "dataset": config.dataset,
                        "language": config.language,
                        "method_id": method_id,
                        "operation": "validate_good_name_provenance",
                        "error_category": "missing_good_name_provenance",
                        "error_type": "ValueError",
                        "error": f"missing resolved Clone good name for provenance key: {method_id}",
                    }
                )
    return errors


def _stage_error(
    config: GoodNameRunConfig,
    operation: str,
    category: str,
    exc: Exception,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "record_id": f"{config.dataset}/{config.language}/good_name",
        "dataset": config.dataset,
        "language": config.language,
        "operation": operation,
        "error_category": category,
        **exception_report(exc),
    }


def _pair_error(
    record: dict[str, Any], method_id: str, method_index: int, exc: CodeOperationError,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "record_id": record["record_id"],
        "pair_id": record["pair_id"],
        "dataset": record["dataset"],
        "language": record["language"],
        "method_id": method_id,
        "method_index": method_index,
        "operation": "apply_good_name_pair",
        "error_category": exc.error_category,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _good_name_record(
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
        record_id=f"{prefix}good_name/{pair_id[len(prefix):]}",
        pair_id=pair_id,
        dataset=dataset,
        language=language,
        condition="good_name",
        expected_label=str(record["expected_label"]),
        methods=(methods[0], methods[1]),
        transformation={
            "kind": "good_name",
            "operation": "rename_method",
            "mappings": [
                {
                    "method_index": method.index,
                    "masked": str(record["methods"][method.index]["name"]),
                    "good_name": method.name,
                }
                for method in methods
            ],
        },
        provenance={
            "upstream_record_id": str(record["record_id"]),
            "upstream_record_hash": sha256_json(record),
        },
    )


def _verify_good_name_population(
    inputs: list[dict[str, Any]],
    successes: list[MethodPairRecord],
    pair_errors: list[dict[str, object]],
) -> None:
    verify_transformed_population(
        inputs,
        successes,
        pair_errors,
        pair_error_operation="apply_good_name_pair",
        pair_id_of=lambda record: record.pair_id,
        verify_success=_verify_successful_record,
    )


def _verify_successful_record(
    expected: dict[str, Any],
    actual: MethodPairRecord,
) -> None:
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


def _write_good_name_artifact(
    staging: Path,
    configuration: dict[str, object],
    inputs: dict[str, str],
    dependencies: dict[str, str],
    records: list[MethodPairRecord],
    method_names: list[dict[str, object]],
    mappings: list[dict[str, object]],
    errors: list[dict[str, object]],
    strategies: dict[str, int],
) -> None:
    records_path = staging / "records.jsonl"
    errors_path = staging / "errors.jsonl"
    language = configuration["language"]
    if not isinstance(language, str):
        raise TypeError("good-name artifact language must be a string")
    method_names_path = staging / "method_names" / f"{language}.jsonl"
    mappings_path = staging / "mappings" / f"{language}.jsonl"
    write_jsonl(records_path, (record.to_dict() for record in records), METHOD_PAIR_SCHEMA)
    write_jsonl(errors_path, errors)
    write_jsonl(method_names_path, method_names)
    write_jsonl(mappings_path, mappings)
    records_text = records_path.read_text(encoding="utf-8")
    errors_text = errors_path.read_text(encoding="utf-8")
    method_names_text = method_names_path.read_text(encoding="utf-8")
    mappings_text = mappings_path.read_text(encoding="utf-8")
    StepManifest.create(
        step="dataset_variant_good_name",
        configuration=configuration,
        inputs=inputs,
        outputs={
            "records.jsonl": records_text,
            "method_names/" + language + ".jsonl": method_names_text,
            "mappings/" + language + ".jsonl": mappings_text,
            "errors.jsonl": errors_text,
        },
        counts={"success": len(records), "skip": 0, "error": len(errors)},
        strategies=strategies,
        dependencies=dependencies,
    ).write(staging / "manifest.json")


def _base_configuration(config: GoodNameRunConfig) -> dict[str, object]:
    return {
        "dataset": config.dataset,
        "language": config.language,
        "condition": "good_name",
        "mask_dir": str(config.mask_dir.resolve()),
        "results_path": str(config.results_path.resolve()),
    }


def _method_name_rows(results: ResolvedGoodNameResults) -> list[dict[str, object]]:
    rows = []
    for method_id, good_name in sorted(results.names.items()):
        source_pair_id, source_method_index = method_id.rsplit("::", 1)
        rows.append(
            {
                "method_id": method_id,
                "source_pair_id": source_pair_id,
                "source_method_index": int(source_method_index),
                "good_name": good_name,
                "model_name": results.model_name,
                "model_path": results.model_path,
            }
        )
    return rows


def _mapping_rows(renamed: list[MethodPairRecord]) -> list[dict[str, object]]:
    return [
        {
            "source_id": record.pair_id,
            "source_path": record.record_id,
            "renames": [
                {"masked": f"method_{method.index}", "good_name": method.name}
                for method in record.methods
            ],
        }
        for record in renamed
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply method-naming results as a canonical variant.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("experiment/output/dataset_variants/good_name") / args.dataset / args.language
    return args


def main() -> int:
    args = parse_args()
    result = run_good_name_variant(
        GoodNameRunConfig(
            args.dataset,
            args.language,
            args.mask_dir,
            args.results,
            args.output_dir,
            args.replace,
        )
    )
    return 1 if result.error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
