from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from lib.artifacts import StepManifest, sha256_json, sha256_text
from lib.data import JsonlValidationError, read_jsonl, write_jsonl
from lib.error_reporting import exception_report
from rename.good_name.embedding_artifacts import CompleteNamePoolInput

from .models import SemanticMismatchSelectionConfig
from .select import MismatchSelectionError


SELECTION_FIELDS = {
    "method_id", "source_pair_id", "source_method_index", "good_name",
    "semantic_mismatch_name", "similarity", "cutoff", "candidate_count",
    "eligible_count", "max_name_uses", "seed", "bottom_fraction",
    "embedding_model", "dimension",
}


class SemanticMismatchSelectionError(ValueError):
    pass


@dataclass(frozen=True)
class CompleteSelection:
    rows: list[dict[str, object]]
    inputs: dict[str, str]
    manifest_hash: str


def selection_configuration(
    config: SemanticMismatchSelectionConfig,
    name_pool: CompleteNamePoolInput | None,
    usage_cap: int | None,
) -> dict[str, object]:
    return {
        "dataset": config.dataset,
        "language": config.language,
        "condition": "semantic_mismatch_selection",
        "embedding_model": config.embedding_model,
        "name_pool_dir": str(config.name_pool_dir.resolve()),
        "seed": config.seed,
        "bottom_fraction": config.bottom_fraction,
        "max_name_uses": usage_cap,
        "similarity_backend": "numpy_matrix",
        "similarity_dtype": "float64",
        "similarity_operation": "matmul_divide_outer_norm",
        "numpy_version": np.__version__,
        "dimension": name_pool.dimension if name_pool else None,
        "method_ids_hash": sha256_json([row["method_id"] for row in name_pool.method_rows]) if name_pool else None,
        "candidate_names_hash": sha256_json([row["name"] for row in name_pool.unique_rows]) if name_pool else None,
        "candidate_embeddings_hash": sha256_json({
            name: embedding.vector for name, embedding in sorted(name_pool.embeddings.items())
        }) if name_pool else None,
    }


def write_selection_artifact(
    staging: Path,
    configuration: dict[str, object],
    inputs: Mapping[str, str],
    dependencies: Mapping[str, str],
    selections: list[dict[str, object]],
    errors: list[dict[str, object]],
) -> None:
    language = configuration["language"]
    if not isinstance(language, str):
        raise TypeError("semantic-mismatch selection language must be a string")
    selections_path = staging / "semantic_mismatch_names" / f"{language}.jsonl"
    errors_path = staging / "errors.jsonl"
    write_jsonl(selections_path, selections)
    write_jsonl(errors_path, errors)
    StepManifest.create(
        step="semantic_mismatch_name_selection",
        configuration=configuration,
        inputs=inputs,
        outputs={
            f"semantic_mismatch_names/{language}.jsonl": selections_path.read_text(encoding="utf-8"),
            "errors.jsonl": errors_path.read_text(encoding="utf-8"),
        },
        counts={"success": len(selections), "skip": 0, "error": len(errors)},
        strategies={"choose_semantic_mismatch_name": len(selections)},
        dependencies=dependencies,
    ).write(staging / "manifest.json")


def selection_stage_error(
    config: SemanticMismatchSelectionConfig, operation: str, exc: Exception,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "record_id": f"{config.dataset}/{config.language}/semantic_mismatch_selection",
        "dataset": config.dataset,
        "language": config.language,
        "operation": operation,
        "error_category": "name_pool_input_validation_error",
        **exception_report(exc),
    }


def selection_method_error(
    config: SemanticMismatchSelectionConfig,
    method: Mapping[str, object],
    exc: MismatchSelectionError,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "record_id": str(method["method_id"]),
        "dataset": config.dataset,
        "language": config.language,
        "method_id": method["method_id"],
        "operation": "choose_semantic_mismatch_name",
        "error_category": "no_eligible_candidate",
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def read_complete_semantic_mismatch_selection(
    selection_dir: Path,
    dataset: str,
    language: str,
    embedding_model: str,
) -> CompleteSelection:
    names_key = f"semantic_mismatch_names/{language}.jsonl"
    try:
        manifest_text = (selection_dir / "manifest.json").read_text(encoding="utf-8")
        names_text = (selection_dir / names_key).read_text(encoding="utf-8")
        errors_text = (selection_dir / "errors.jsonl").read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SemanticMismatchSelectionError("semantic-mismatch selection artifact cannot be read") from exc
    _validate_manifest(manifest, names_key, names_text, errors_text, dataset, language, embedding_model)
    try:
        rows = [dict(row) for row in read_jsonl(selection_dir / names_key)]
        errors = [dict(row) for row in read_jsonl(selection_dir / "errors.jsonl")]
    except (OSError, UnicodeError, JsonlValidationError) as exc:
        raise SemanticMismatchSelectionError("semantic-mismatch selection JSONL cannot be read") from exc
    counts = manifest["counts"]
    if errors or counts["error"] != len(errors) or counts["success"] != len(rows):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest counts do not match rows")
    configuration = manifest["configuration"]
    _validate_selection_rows(rows, configuration)
    return CompleteSelection(
        rows,
        {
            f"selection/{names_key}": names_text,
            "selection/errors.jsonl": errors_text,
            "selection/manifest.json": manifest_text,
        },
        str(manifest["content_hash"]),
    )


def _validate_manifest(
    manifest: object,
    names_key: str,
    names_text: str,
    errors_text: str,
    dataset: str,
    language: str,
    embedding_model: str,
) -> None:
    if not isinstance(manifest, dict):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest must be an object")
    stable_names = (
        "schema_version", "step", "status", "configuration", "inputs", "outputs",
        "counts", "strategies", "dependencies",
    )
    if any(name not in manifest for name in stable_names):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest is missing stable fields")
    if manifest.get("content_hash") != sha256_json({name: manifest[name] for name in stable_names}):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest content hash does not match")
    if manifest.get("schema_version") != "1.0" or manifest.get("step") != "semantic_mismatch_name_selection":
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest step is invalid")
    if manifest.get("status") != "complete":
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest status must be complete")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict) or (
        configuration.get("dataset") != dataset
        or configuration.get("language") != language
        or configuration.get("embedding_model") != embedding_model
        or configuration.get("condition") != "semantic_mismatch_selection"
    ):
        raise SemanticMismatchSelectionError("semantic-mismatch selection group or model does not match request")
    _validate_complete_configuration(configuration)
    counts = manifest.get("counts")
    if not isinstance(counts, dict) or any(type(counts.get(name)) is not int for name in ("success", "skip", "error")):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest counts are invalid")
    if counts["skip"] != 0 or counts["error"] != 0:
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest must have zero skipped and error rows")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or outputs.get(names_key) != sha256_text(names_text) or outputs.get("errors.jsonl") != sha256_text(errors_text):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest output hash does not match")


def _validate_complete_configuration(configuration: Mapping[str, object]) -> None:
    if (
        type(configuration.get("seed")) is not int
        or type(configuration.get("bottom_fraction")) not in {int, float}
        or not math.isfinite(float(configuration["bottom_fraction"]))
        or not 0.0 < float(configuration["bottom_fraction"]) <= 1.0
        or type(configuration.get("max_name_uses")) is not int
        or configuration["max_name_uses"] < 1
        or type(configuration.get("dimension")) is not int
        or configuration["dimension"] < 1
        or configuration.get("similarity_backend") != "numpy_matrix"
        or configuration.get("similarity_dtype") != "float64"
        or configuration.get("similarity_operation") != "matmul_divide_outer_norm"
        or not isinstance(configuration.get("numpy_version"), str)
        or not configuration["numpy_version"]
        or any(not isinstance(configuration.get(name), str) or not configuration[name] for name in (
            "method_ids_hash", "candidate_names_hash", "candidate_embeddings_hash",
        ))
    ):
        raise SemanticMismatchSelectionError("semantic-mismatch selection manifest configuration is invalid")


def _validate_selection_rows(rows: list[dict[str, object]], configuration: Mapping[str, object]) -> None:
    method_ids: list[str] = []
    selected_names: Counter[str] = Counter()
    source_prefix = f"{configuration['dataset']}/{configuration['language']}/"
    for row in rows:
        if set(row) != SELECTION_FIELDS:
            raise SemanticMismatchSelectionError("semantic-mismatch selection row has invalid semantic fields")
        method_id = row["method_id"]
        source_pair_id = row["source_pair_id"]
        source_method_index = row["source_method_index"]
        good_name = row["good_name"]
        mismatch_name = row["semantic_mismatch_name"]
        if not isinstance(source_pair_id, str) or not source_pair_id.startswith(source_prefix):
            raise SemanticMismatchSelectionError(
                "semantic-mismatch selection source_pair_id does not match requested group: "
                f"{source_pair_id!r}"
            )
        if (
            not isinstance(method_id, str)
            or type(source_method_index) is not int
            or source_method_index not in {0, 1}
            or not isinstance(good_name, str)
            or not good_name
            or not isinstance(mismatch_name, str)
            or not mismatch_name
            or mismatch_name == good_name
            or method_id != f"{source_pair_id}::{source_method_index}"
        ):
            raise SemanticMismatchSelectionError("semantic-mismatch selection row identity is invalid")
        if any(row[name] != configuration.get(name) for name in (
            "embedding_model", "dimension", "seed", "bottom_fraction", "max_name_uses",
        )):
            raise SemanticMismatchSelectionError("semantic-mismatch selection row does not match manifest configuration")
        if (
            type(row["candidate_count"]) is not int
            or type(row["eligible_count"]) is not int
            or row["candidate_count"] < 1
            or row["eligible_count"] < 1
            or row["eligible_count"] > row["candidate_count"]
            or type(row["similarity"]) not in {int, float}
            or type(row["cutoff"]) not in {int, float}
            or not math.isfinite(float(row["similarity"]))
            or not math.isfinite(float(row["cutoff"]))
            or float(row["similarity"]) > float(row["cutoff"])
        ):
            raise SemanticMismatchSelectionError("semantic-mismatch selection row decision is invalid")
        method_ids.append(method_id)
        selected_names[mismatch_name] += 1
    if len(set(method_ids)) != len(method_ids):
        raise SemanticMismatchSelectionError("duplicate semantic-mismatch selection method ID")
    if method_ids != sorted(method_ids):
        raise SemanticMismatchSelectionError("semantic-mismatch selection rows are not in method ID order")
    if configuration.get("method_ids_hash") != sha256_json(method_ids):
        raise SemanticMismatchSelectionError("semantic-mismatch selection method IDs hash does not match rows")
    max_name_uses = configuration["max_name_uses"]
    if not isinstance(max_name_uses, int):
        raise AssertionError("validated selection max_name_uses must be an integer")
    if any(count > max_name_uses for count in selected_names.values()):
        raise SemanticMismatchSelectionError("semantic-mismatch selection usage cap is exceeded")
