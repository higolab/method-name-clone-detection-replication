from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from lib.artifacts import StepManifest, sha256_json, sha256_text
from lib.data import (
    CanonicalVariantError,
    JsonlValidationError,
    read_complete_variant_records,
    read_jsonl,
    write_jsonl,
)

from .embedding_validation import (
    EmbeddingApiError,
    NameEmbeddingProtocolError,
    ValidatedEmbedding,
    merge_dimension,
    validate_embedding_row,
)
from .name_pool import build_name_pool


@dataclass(frozen=True)
class NameEmbeddingConfig:
    dataset: str
    language: str
    embedding_model: str
    good_name_dir: Path
    output_dir: Path
    cache_path: Path | None = None
    batch_size: int = 128
    replace: bool = False


@dataclass(frozen=True)
class NameEmbeddingResult:
    success_count: int
    error_count: int
    reused_count: int
    generated_count: int
    output_dir: Path


@dataclass(frozen=True)
class GoodNameInput:
    method_rows: list[dict[str, object]]
    unique_rows: list[dict[str, object]]
    inputs: dict[str, str]
    manifest_hash: str


@dataclass(frozen=True)
class CompleteNamePoolInput:
    method_rows: list[dict[str, object]]
    unique_rows: list[dict[str, object]]
    embeddings: dict[str, ValidatedEmbedding]
    dimension: int
    inputs: dict[str, str]
    manifest_hash: str


@dataclass
class NamePoolArtifact:
    inputs: dict[str, str] = field(default_factory=dict)
    method_rows: list[dict[str, object]] = field(default_factory=list)
    unique_rows: list[dict[str, object]] = field(default_factory=list)
    embeddings: dict[str, ValidatedEmbedding] = field(default_factory=dict)
    errors: list[dict[str, object]] = field(default_factory=list)
    requested_count: int = 0
    reused_count: int = 0
    generated_count: int = 0
    stale_cache_count: int = 0
    failed_name_count: int = 0
    failed_batch_count: int = 0
    api_usage: list[dict[str, int]] = field(default_factory=list)
    dependencies: dict[str, str] = field(default_factory=dict)
    batch_provenance: dict[str, object] | None = None


def read_good_name_input(config: NameEmbeddingConfig) -> GoodNameInput:
    variant = read_complete_variant_records(
        config.good_name_dir, config.dataset, config.language, "good_name"
    )
    method_names_path = config.good_name_dir / "method_names" / f"{config.language}.jsonl"
    method_names_text = method_names_path.read_text(encoding="utf-8")
    manifest = json.loads(variant.inputs["variant/manifest.json"])
    if not isinstance(manifest, dict):
        raise NameEmbeddingProtocolError("good-name manifest must be an object")
    method_names_key = f"method_names/{config.language}.jsonl"
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or outputs.get(method_names_key) != sha256_text(method_names_text):
        raise NameEmbeddingProtocolError("good-name manifest method_names hash does not match input")
    rows = [dict(row) for row in read_jsonl(method_names_path)]
    validate_method_name_rows(rows, variant.records, config)
    return GoodNameInput(
        sorted(rows, key=lambda row: str(row["method_id"])),
        build_name_pool(rows),
        {**variant.inputs, method_names_key: method_names_text},
        variant.manifest_hash,
    )


def partial_good_name_inputs(config: NameEmbeddingConfig) -> dict[str, str]:
    method_names_path = config.good_name_dir / "method_names" / f"{config.language}.jsonl"
    try:
        return {f"method_names/{config.language}.jsonl": method_names_path.read_text(encoding="utf-8")}
    except (OSError, UnicodeError):
        return {}


def read_complete_name_pool_input(
    name_pool_dir: Path,
    dataset: str,
    language: str,
    embedding_model: str,
) -> CompleteNamePoolInput:
    required_outputs = (
        f"method_names/{language}.jsonl",
        f"unique_names/{language}.jsonl",
        f"name_embeddings/{language}.jsonl",
        f"method_name_embeddings/{language}.jsonl",
        "errors.jsonl",
    )
    manifest_path = name_pool_dir / "manifest.json"
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise NameEmbeddingProtocolError("name-pool manifest cannot be read") from exc
    if not isinstance(manifest, dict):
        raise NameEmbeddingProtocolError("name-pool manifest must be an object")
    stable_names = (
        "schema_version", "step", "status", "configuration", "inputs", "outputs",
        "counts", "strategies", "dependencies",
    )
    if any(name not in manifest for name in stable_names):
        raise NameEmbeddingProtocolError("name-pool manifest is missing stable content-hash fields")
    if manifest.get("content_hash") != sha256_json({name: manifest[name] for name in stable_names}):
        raise NameEmbeddingProtocolError("name-pool manifest content hash does not match manifest fields")
    if manifest.get("schema_version") != "1.0" or manifest.get("step") != "good_name_embeddings":
        raise NameEmbeddingProtocolError("name-pool manifest does not describe good-name embeddings")
    if manifest.get("status") != "complete":
        raise NameEmbeddingProtocolError("name-pool manifest status must be complete")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict):
        raise NameEmbeddingProtocolError("name-pool manifest configuration must be an object")
    if (
        configuration.get("dataset") != dataset
        or configuration.get("language") != language
        or configuration.get("embedding_model") != embedding_model
    ):
        raise NameEmbeddingProtocolError("name-pool manifest group or embedding model does not match request")
    counts = manifest.get("counts")
    if not isinstance(counts, dict) or any(
        type(counts.get(name)) is not int for name in ("success", "skip", "error")
    ):
        raise NameEmbeddingProtocolError("name-pool manifest counts must contain integers")
    if counts["skip"] != 0 or counts["error"] != 0:
        raise NameEmbeddingProtocolError("name-pool manifest must have zero skipped and error rows")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or any(
        not isinstance(path, str) or not isinstance(digest, str) or not digest
        for path, digest in outputs.items()
    ):
        raise NameEmbeddingProtocolError("name-pool manifest outputs must map paths to hashes")
    if any(path not in outputs for path in required_outputs):
        raise NameEmbeddingProtocolError("name-pool manifest is missing a required output")
    root = name_pool_dir.resolve()
    output_texts: dict[str, str] = {}
    for relative_path, digest in outputs.items():
        path = Path(relative_path)
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise NameEmbeddingProtocolError("name-pool manifest output path is not contained in root")
        resolved = (name_pool_dir / path).resolve()
        if root not in resolved.parents:
            raise NameEmbeddingProtocolError("name-pool manifest output path is not contained in root")
        try:
            text = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise NameEmbeddingProtocolError(f"name-pool output cannot be read: {relative_path}") from exc
        if sha256_text(text) != digest:
            raise NameEmbeddingProtocolError(f"name-pool output hash does not match: {relative_path}")
        output_texts[relative_path] = text
    try:
        method_rows = [dict(row) for row in read_jsonl(name_pool_dir / f"method_names/{language}.jsonl")]
        unique_rows = [dict(row) for row in read_jsonl(name_pool_dir / f"unique_names/{language}.jsonl")]
        embedding_rows = [dict(row) for row in read_jsonl(name_pool_dir / f"name_embeddings/{language}.jsonl")]
        method_embedding_rows = [
            dict(row)
            for row in read_jsonl(name_pool_dir / f"method_name_embeddings/{language}.jsonl")
        ]
        error_rows = [dict(row) for row in read_jsonl(name_pool_dir / "errors.jsonl")]
    except (OSError, UnicodeError, JsonlValidationError) as exc:
        raise NameEmbeddingProtocolError("name-pool JSONL cannot be read") from exc
    if error_rows or counts["error"] != len(error_rows):
        raise NameEmbeddingProtocolError("name-pool errors.jsonl does not match complete manifest")
    _validate_name_pool_method_rows(method_rows, dataset, language)
    if unique_rows != build_name_pool(method_rows):
        raise NameEmbeddingProtocolError("name-pool unique names do not match method names")
    embeddings: dict[str, ValidatedEmbedding] = {}
    dimension: int | None = None
    expected_embedding_fields = {"name", "model", "embedding", "norm", "count", "method_ids"}
    for row in embedding_rows:
        if set(row) != expected_embedding_fields:
            raise NameEmbeddingProtocolError("name-pool embedding row has invalid semantic fields")
        embedding = validate_embedding_row(row, embedding_model, "name-pool")
        if embedding.name in embeddings:
            raise NameEmbeddingProtocolError(f"duplicate name-pool embedding: {embedding.name}")
        dimension = merge_dimension(dimension, embedding.vector, "name-pool embedding")
        embeddings[embedding.name] = embedding
    expected_names = {str(row["name"]) for row in unique_rows}
    if set(embeddings) != expected_names:
        raise NameEmbeddingProtocolError("name-pool embeddings do not match unique names")
    _validate_embedding_name_identity(embedding_rows, unique_rows)
    _validate_method_embedding_identity(
        method_embedding_rows, method_rows, embeddings, embedding_model, language
    )
    if counts["success"] != len(embeddings) or dimension is None:
        raise NameEmbeddingProtocolError("name-pool success count does not match embeddings")
    if type(configuration.get("dimension")) is not int or configuration.get("dimension") != dimension:
        raise NameEmbeddingProtocolError("name-pool manifest dimension does not match embeddings")
    return CompleteNamePoolInput(
        sorted(method_rows, key=lambda row: str(row["method_id"])),
        unique_rows,
        embeddings,
        dimension,
        {f"name_pool/{path}": text for path, text in output_texts.items()} | {"name_pool/manifest.json": manifest_text},
        str(manifest["content_hash"]),
    )


def _validate_embedding_name_identity(
    embedding_rows: list[dict[str, object]], unique_rows: list[dict[str, object]],
) -> None:
    unique_by_name = {str(row["name"]): row for row in unique_rows}
    for row in embedding_rows:
        name = row["name"]
        if not isinstance(name, str) or name not in unique_by_name:
            raise NameEmbeddingProtocolError("name-pool embedding name is not in unique names")
        unique = unique_by_name[name]
        if row["count"] != unique["count"] or row["method_ids"] != unique["method_ids"]:
            raise NameEmbeddingProtocolError("name-pool embedding count or method IDs do not match unique names")


def _validate_method_embedding_identity(
    rows: list[dict[str, object]],
    method_rows: list[dict[str, object]],
    embeddings: Mapping[str, ValidatedEmbedding],
    embedding_model: str,
    language: str,
) -> None:
    required = {
        "method_id", "source_pair_id", "source_method_index", "good_name",
        "embedding_name", "embedding_model", "embedding_norm", "embedding_file",
        "has_embedding",
    }
    methods_by_id = {str(row["method_id"]): row for row in method_rows}
    if len(rows) != len(methods_by_id):
        raise NameEmbeddingProtocolError("method-name embeddings do not have one row per method")
    seen_ids: set[str] = set()
    for row in rows:
        if set(row) != required:
            raise NameEmbeddingProtocolError("method-name embedding row has invalid semantic fields")
        method_id = row["method_id"]
        if not isinstance(method_id, str) or method_id in seen_ids:
            raise NameEmbeddingProtocolError("duplicate or invalid method-name embedding method ID")
        method = methods_by_id.get(method_id)
        if method is None:
            raise NameEmbeddingProtocolError("method-name embedding has an extra method ID")
        source_pair_id = row["source_pair_id"]
        source_method_index = row["source_method_index"]
        embedding_norm = row["embedding_norm"]
        if (
            not isinstance(source_pair_id, str)
            or not source_pair_id
            or type(source_method_index) is not int
            or source_method_index not in {0, 1}
            or type(embedding_norm) not in {int, float}
            or not math.isfinite(float(embedding_norm))
        ):
            raise NameEmbeddingProtocolError(
                f"method-name embedding row has invalid typed identity: {method_id}"
            )
        if any(row[name] != method[name] for name in (
            "source_pair_id", "source_method_index", "good_name",
        )):
            raise NameEmbeddingProtocolError("method-name embedding does not match method identity")
        good_name = method["good_name"]
        if not isinstance(good_name, str):
            raise AssertionError("validated method row good_name must be a string")
        embedding = embeddings[good_name]
        if (
            row["embedding_name"] != good_name
            or row["embedding_model"] != embedding_model
            or row["embedding_norm"] != embedding.norm
            or row["embedding_file"] != f"name_embeddings/{language}.jsonl"
            or row["has_embedding"] is not True
        ):
            raise NameEmbeddingProtocolError("method-name embedding does not match validated name embedding")
        seen_ids.add(method_id)
    if seen_ids != set(methods_by_id):
        raise NameEmbeddingProtocolError("method-name embeddings are missing method IDs")


def _validate_name_pool_method_rows(
    rows: list[dict[str, object]], dataset: str, language: str,
) -> None:
    required = {
        "method_id", "source_pair_id", "source_method_index", "good_name", "model_name", "model_path",
    }
    method_ids: set[str] = set()
    prefix = f"{dataset}/{language}/"
    for row in rows:
        if set(row) != required:
            raise NameEmbeddingProtocolError("name-pool method_names row has invalid semantic fields")
        method_id = row["method_id"]
        source_pair_id = row["source_pair_id"]
        source_method_index = row["source_method_index"]
        good_name = row["good_name"]
        if (
            not isinstance(method_id, str)
            or not isinstance(source_pair_id, str)
            or type(source_method_index) is not int
            or source_method_index not in {0, 1}
            or not isinstance(good_name, str)
            or not good_name
            or not isinstance(row["model_name"], str)
            or not row["model_name"]
            or not isinstance(row["model_path"], str)
            or not row["model_path"]
        ):
            raise NameEmbeddingProtocolError("name-pool method_names row has invalid identity")
        if method_id != f"{source_pair_id}::{source_method_index}" or not method_id.startswith(prefix):
            raise NameEmbeddingProtocolError("name-pool method ID does not match requested identity")
        if method_id in method_ids:
            raise NameEmbeddingProtocolError(f"duplicate name-pool method ID: {method_id}")
        method_ids.add(method_id)


def validate_method_name_rows(
    rows: list[dict[str, object]], records: list[dict[str, object]], config: NameEmbeddingConfig,
) -> None:
    expected_ids: set[str] = set()
    for record in records:
        if record["expected_label"] != "Clone":
            continue
        for method in record["methods"]:
            pair_id = method["source_pair_id"]
            index = method["source_method_index"]
            if not isinstance(pair_id, str) or type(index) is not int:
                raise NameEmbeddingProtocolError("canonical source method identity is invalid")
            method_id = f"{pair_id}::{index}"
            if method_id in expected_ids:
                raise NameEmbeddingProtocolError(f"duplicate canonical source method ID: {method_id}")
            expected_ids.add(method_id)
    required = {
        "method_id", "source_pair_id", "source_method_index", "good_name", "model_name", "model_path",
    }
    actual_ids: set[str] = set()
    for row in rows:
        if set(row) != required:
            raise NameEmbeddingProtocolError("good-name method_names row has invalid semantic fields")
        method_id = row["method_id"]
        pair_id = row["source_pair_id"]
        index = row["source_method_index"]
        good_name = row["good_name"]
        if (
            not isinstance(method_id, str)
            or not isinstance(pair_id, str)
            or type(index) is not int
            or not isinstance(good_name, str)
            or not good_name
        ):
            raise NameEmbeddingProtocolError("good-name method_names row has invalid identity")
        if method_id != f"{pair_id}::{index}":
            raise NameEmbeddingProtocolError(f"good-name method ID does not match row identity: {method_id}")
        if method_id in actual_ids:
            raise NameEmbeddingProtocolError(f"duplicate good-name method ID: {method_id}")
        actual_ids.add(method_id)
    if actual_ids != expected_ids:
        raise NameEmbeddingProtocolError(
            "good-name method IDs do not match canonical source methods: "
            f"missing={sorted(expected_ids - actual_ids)}, extra={sorted(actual_ids - expected_ids)}"
        )
    if any(not method_id.startswith(f"{config.dataset}/{config.language}/") for method_id in actual_ids):
        raise NameEmbeddingProtocolError("good-name method ID does not match requested dataset/language")


def write_name_pool_artifact(staging: Path, config: NameEmbeddingConfig, artifact: NamePoolArtifact) -> None:
    language = config.language
    paths = {
        "method_names": staging / "method_names" / f"{language}.jsonl",
        "unique_names": staging / "unique_names" / f"{language}.jsonl",
        "name_embeddings": staging / "name_embeddings" / f"{language}.jsonl",
        "method_name_embeddings": staging / "method_name_embeddings" / f"{language}.jsonl",
        "errors": staging / "errors.jsonl",
    }
    write_jsonl(paths["method_names"], artifact.method_rows)
    write_jsonl(paths["unique_names"], artifact.unique_rows)
    write_jsonl(paths["name_embeddings"], _name_embedding_rows(artifact))
    write_jsonl(paths["method_name_embeddings"], _method_embedding_rows(artifact, language))
    write_jsonl(paths["errors"], artifact.errors)
    outputs = {
        f"method_names/{language}.jsonl": paths["method_names"].read_text(encoding="utf-8"),
        f"unique_names/{language}.jsonl": paths["unique_names"].read_text(encoding="utf-8"),
        f"name_embeddings/{language}.jsonl": paths["name_embeddings"].read_text(encoding="utf-8"),
        f"method_name_embeddings/{language}.jsonl": paths["method_name_embeddings"].read_text(encoding="utf-8"),
        "errors.jsonl": paths["errors"].read_text(encoding="utf-8"),
    }
    execution_configuration = {
        "cache_path": str(config.cache_path.resolve()) if config.cache_path else None,
        "batch_size": config.batch_size,
    }
    strategies = {
        "cache_reuse": artifact.reused_count,
        "openai_embeddings": artifact.generated_count,
        "failed_name_count": artifact.failed_name_count,
        "failed_batch_count": artifact.failed_batch_count,
    }
    if artifact.batch_provenance is not None:
        execution_configuration = dict(artifact.batch_provenance)
        strategies = {
            "openai_embedding_batch": artifact.generated_count,
            "failed_name_count": artifact.failed_name_count,
            "failed_batch_count": artifact.failed_batch_count,
        }
    StepManifest.create(
        step="good_name_embeddings",
        configuration={
            "dataset": config.dataset,
            "language": language,
            "condition": "good_name",
            "embedding_model": config.embedding_model,
            "good_name_dir": str(config.good_name_dir.resolve()),
            "output_dir": str(config.output_dir.resolve()),
            **execution_configuration,
            "requested_count": artifact.requested_count,
            "reused_count": artifact.reused_count,
            "generated_count": artifact.generated_count,
            "stale_cache_name_count": artifact.stale_cache_count,
            "failed_name_count": artifact.failed_name_count,
            "failed_batch_count": artifact.failed_batch_count,
            "dimension": single_dimension(artifact.embeddings),
            "api_response_usage": artifact.api_usage,
        },
        inputs=artifact.inputs,
        outputs=outputs,
        counts={"success": len(artifact.embeddings), "skip": 0, "error": len(artifact.errors)},
        strategies=strategies,
        dependencies=artifact.dependencies,
    ).write(staging / "manifest.json")


def stage_error(config: NameEmbeddingConfig, operation: str, category: str, exc: Exception) -> dict[str, object]:
    cause = reported_exception(exc)
    return {
        "schema_version": "1.0",
        "record_id": f"{config.dataset}/{config.language}/name_pool",
        "dataset": config.dataset,
        "language": config.language,
        "operation": operation,
        "error_category": category,
        "error_type": type(cause).__name__,
        "error": str(cause),
        "cause": {"type": type(cause).__name__, "message": str(cause)},
    }


def failed_name_errors(
    config: NameEmbeddingConfig, batch_index: int, names: list[str], category: str, exc: Exception,
) -> list[dict[str, object]]:
    cause = reported_exception(exc)
    return [
        {
            "schema_version": "1.0",
            "record_id": f"{config.dataset}/{config.language}/name_pool/batch/{batch_index}/{name}",
            "dataset": config.dataset,
            "language": config.language,
            "operation": "create_name_embeddings",
            "error_category": category,
            "error_type": type(cause).__name__,
            "error": str(cause),
            "cause": {"type": type(cause).__name__, "message": str(cause)},
            "batch_index": batch_index,
            "name": name,
        }
        for name in names
    ]


def failed_batch_name_errors(
    config: NameEmbeddingConfig,
    custom_id: str,
    names: list[str],
    category: str,
    exc: Exception,
) -> list[dict[str, object]]:
    cause = reported_exception(exc)
    return [
        {
            "schema_version": "1.0",
            "record_id": f"{config.dataset}/{config.language}/name_pool/{custom_id}/{name}",
            "dataset": config.dataset,
            "language": config.language,
            "operation": "merge_good_name_embedding_batch",
            "error_category": category,
            "error_type": type(cause).__name__,
            "error": str(cause),
            "cause": {"type": type(cause).__name__, "message": str(cause)},
            "custom_id": custom_id,
            "name": name,
        }
        for name in names
    ]


def reported_exception(exc: Exception) -> Exception:
    if isinstance(exc, (CanonicalVariantError, EmbeddingApiError)) and exc.__cause__:
        return exc.__cause__
    return exc


def _name_embedding_rows(artifact: NamePoolArtifact):
    for row in artifact.unique_rows:
        embedding = artifact.embeddings.get(str(row["name"]))
        if embedding is not None:
            yield {
                "name": row["name"], "model": embedding.model, "embedding": embedding.vector,
                "norm": embedding.norm, "count": row["count"], "method_ids": row["method_ids"],
            }


def _method_embedding_rows(artifact: NamePoolArtifact, language: str):
    embedding_file = f"name_embeddings/{language}.jsonl"
    for row in artifact.method_rows:
        embedding = artifact.embeddings.get(str(row["good_name"]))
        yield {
            "method_id": row["method_id"], "source_pair_id": row["source_pair_id"],
            "source_method_index": row["source_method_index"], "good_name": row["good_name"],
            "embedding_name": row["good_name"], "embedding_model": embedding.model if embedding else None,
            "embedding_norm": embedding.norm if embedding else None, "embedding_file": embedding_file,
            "has_embedding": embedding is not None,
        }


def single_dimension(embeddings: Mapping[str, ValidatedEmbedding]) -> int | None:
    dimensions = {len(embedding.vector) for embedding in embeddings.values()}
    if len(dimensions) > 1:
        raise AssertionError("validated embeddings have inconsistent dimensions")
    return next(iter(dimensions), None)
