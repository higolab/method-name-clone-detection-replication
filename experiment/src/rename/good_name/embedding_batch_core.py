from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from lib.artifacts import AtomicDirectory, sha256_json, sha256_text
from lib.data import read_jsonl

from .embedding_artifacts import (
    NameEmbeddingConfig,
    NameEmbeddingResult,
    NamePoolArtifact,
    failed_batch_name_errors,
    read_good_name_input,
    stage_error,
    write_name_pool_artifact,
)
from .embedding_validation import (
    EmbeddingApiError, EmbeddingResponse, EmbeddingResponseItem,
    NameEmbeddingProtocolError, validate_embedding_response,
)


BATCH_ENDPOINT = "/v1/embeddings"
COMPLETION_WINDOW = "24h"
PREPARED_FILES = ("input.jsonl", "manifest.jsonl", "prepared.json", "summary.json")


@dataclass(frozen=True)
class PreparedEmbeddingBatch:
    dataset: str
    language: str
    embedding_model: str
    request_size: int
    method_count: int
    unique_name_count: int
    request_count: int
    prepared_hash: str


def prepare_embedding_batch(
    config: NameEmbeddingConfig,
    work_dir: Path,
    *,
    request_size: int = 128,
) -> PreparedEmbeddingBatch:
    if request_size < 1:
        raise ValueError("embedding Batch request size must be at least 1")
    source = read_good_name_input(config)
    names = [str(row["name"]) for row in source.unique_rows]
    if not names:
        raise NameEmbeddingProtocolError("good-name unique-name population is empty")
    requests: list[dict[str, object]] = []
    manifest: list[dict[str, object]] = []
    for request_index, start in enumerate(range(0, len(names), request_size)):
        request_names = names[start:start + request_size]
        custom_id = f"embedding-request-{request_index:06d}"
        request = {
            "custom_id": custom_id,
            "method": "POST",
            "url": BATCH_ENDPOINT,
            "body": {
                "model": config.embedding_model,
                "input": request_names,
            },
        }
        requests.append(request)
        manifest.append({
            "custom_id": custom_id,
            "request_index": request_index,
            "names": request_names,
            "model": config.embedding_model,
            "request_sha256": sha256_json(request),
        })

    input_text = _jsonl_text(requests)
    manifest_text = _jsonl_text(manifest)
    prepared_fields: dict[str, object] = {
        "schema_version": "1.0",
        "operation": "prepare_good_name_embedding_batch",
        "dataset": config.dataset,
        "language": config.language,
        "embedding_model": config.embedding_model,
        "endpoint": BATCH_ENDPOINT,
        "completion_window": COMPLETION_WINDOW,
        "request_size": request_size,
        "method_count": len(source.method_rows),
        "unique_name_count": len(names),
        "request_count": len(requests),
        "good_name_dir": str(config.good_name_dir.resolve()),
        "output_dir": str(config.output_dir.resolve()),
        "good_name_manifest_hash": source.manifest_hash,
        "input_sha256": sha256_text(input_text),
        "manifest_sha256": sha256_text(manifest_text),
    }
    prepared_fields["content_hash"] = sha256_json(prepared_fields)
    prepared_text = _json_text(prepared_fields)
    summary_text = _json_text({
        "dataset": config.dataset,
        "language": config.language,
        "embedding_model": config.embedding_model,
        "method_count": len(source.method_rows),
        "unique_name_count": len(names),
        "request_count": len(requests),
        "request_size": request_size,
    })

    if (work_dir / "batch.json").is_file():
        existing = _read_prepared(work_dir / "prepared.json")
        if existing.get("content_hash") != prepared_fields["content_hash"]:
            raise NameEmbeddingProtocolError(
                "prepared identity differs from existing submitted Batch state"
            )
        return validate_prepared_embedding_batch(work_dir, config)

    with AtomicDirectory(work_dir, replace=work_dir.exists()) as staging:
        (staging / "input.jsonl").write_text(input_text, encoding="utf-8")
        (staging / "manifest.jsonl").write_text(manifest_text, encoding="utf-8")
        (staging / "prepared.json").write_text(prepared_text, encoding="utf-8")
        (staging / "summary.json").write_text(summary_text, encoding="utf-8")
    return validate_prepared_embedding_batch(work_dir, config)


def merge_embedding_batch(config: NameEmbeddingConfig, work_dir: Path) -> NameEmbeddingResult:
    prepared_summary = validate_prepared_embedding_batch(work_dir, config)
    source = read_good_name_input(config)
    prepared = _read_prepared(work_dir / "prepared.json")
    if source.manifest_hash != prepared["good_name_manifest_hash"]:
        raise NameEmbeddingProtocolError(
            "good-name input changed after Embedding Batch preparation"
        )
    manifest = [dict(row) for row in read_jsonl(work_dir / "manifest.jsonl")]
    expected_names = [str(row["name"]) for row in source.unique_rows]
    prepared_names = [str(name) for row in manifest for name in row["names"]]
    if prepared_names != expected_names:
        raise NameEmbeddingProtocolError(
            "prepared Embedding Batch names differ from current good-name population"
        )
    batch_state, downloaded_inputs = _read_downloaded_batch_state(
        work_dir, prepared_summary.prepared_hash
    )
    response_rows: list[dict[str, object]] = []
    for name in ("output.jsonl", "error.jsonl"):
        if name in downloaded_inputs:
            response_rows.extend(dict(row) for row in read_jsonl(work_dir / name))

    artifact = NamePoolArtifact(
        inputs={
            **source.inputs,
            **{
                f"embedding_batch/{name}": (work_dir / name).read_text(encoding="utf-8")
                for name in (
                    "input.jsonl", "manifest.jsonl", "prepared.json", "summary.json",
                    "batch.json", *downloaded_inputs,
                )
            },
        },
        method_rows=source.method_rows,
        unique_rows=source.unique_rows,
        requested_count=len(expected_names),
        dependencies={
            "good_name_manifest": source.manifest_hash,
            "embedding_batch_prepared": prepared_summary.prepared_hash,
        },
        batch_provenance={
            "execution_mode": "openai_batch",
            "batch_id": batch_state["id"],
            "batch_endpoint": BATCH_ENDPOINT,
            "completion_window": COMPLETION_WINDOW,
            "prepared_hash": prepared_summary.prepared_hash,
            "request_size": prepared_summary.request_size,
            "request_count": prepared_summary.request_count,
            "downloaded_artifacts": downloaded_inputs,
        },
    )
    expected_custom_ids = {str(row["custom_id"]) for row in manifest}
    rows_by_custom_id: dict[str, list[dict[str, object]]] = {}
    for row in response_rows:
        custom_id = row.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            artifact.errors.append(stage_error(
                config, "merge_good_name_embedding_batch", "invalid_batch_response",
                NameEmbeddingProtocolError("Batch response row has no non-empty custom_id"),
            ))
            continue
        if custom_id not in expected_custom_ids:
            artifact.errors.append(stage_error(
                config, "merge_good_name_embedding_batch", "unexpected_batch_response",
                NameEmbeddingProtocolError(
                    f"Batch response custom_id is not in prepared manifest: {custom_id}"
                ),
            ))
            continue
        rows_by_custom_id.setdefault(custom_id, []).append(row)

    dimension: int | None = None
    for binding in manifest:
        custom_id = str(binding["custom_id"])
        names = [str(name) for name in binding["names"]]
        rows = rows_by_custom_id.get(custom_id, [])
        if len(rows) != 1:
            category = "missing_batch_response" if not rows else "duplicate_batch_response"
            error = NameEmbeddingProtocolError(
                f"{custom_id} has {len(rows)} downloaded response rows; expected exactly one"
            )
            artifact.errors.extend(
                failed_batch_name_errors(config, custom_id, names, category, error)
            )
            artifact.failed_batch_count += 1
            artifact.failed_name_count += len(names)
            continue
        try:
            response = _parse_embedding_batch_response(rows[0], custom_id)
            embeddings, dimension = validate_embedding_response(
                response, names, config.embedding_model, dimension
            )
        except EmbeddingApiError as exc:
            artifact.errors.extend(failed_batch_name_errors(
                config, custom_id, names, "batch_provider_error", exc
            ))
            artifact.failed_batch_count += 1
            artifact.failed_name_count += len(names)
            continue
        except (NameEmbeddingProtocolError, TypeError, ValueError) as exc:
            artifact.errors.extend(failed_batch_name_errors(
                config, custom_id, names, "invalid_batch_response", exc
            ))
            artifact.failed_batch_count += 1
            artifact.failed_name_count += len(names)
            continue
        artifact.embeddings.update(embeddings)
        artifact.generated_count += len(embeddings)
        if response.usage is not None:
            artifact.api_usage.append(dict(response.usage))

    with AtomicDirectory(config.output_dir, replace=config.output_dir.exists()) as staging:
        write_name_pool_artifact(staging, config, artifact)
    return NameEmbeddingResult(
        len(artifact.embeddings), len(artifact.errors), 0,
        artifact.generated_count, config.output_dir,
    )


def _read_downloaded_batch_state(
    work_dir: Path, prepared_hash: str,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    path = work_dir / "batch.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise NameEmbeddingProtocolError("downloaded Embedding Batch state cannot be read") from exc
    if not isinstance(value, dict):
        raise NameEmbeddingProtocolError("downloaded Embedding Batch state must be an object")
    state = dict(value)
    if (
        not isinstance(state.get("id"), str)
        or not state["id"]
        or state.get("endpoint") != BATCH_ENDPOINT
        or state.get("status") != "completed"
        or state.get("prepared_hash") != prepared_hash
    ):
        raise NameEmbeddingProtocolError(
            "downloaded Embedding Batch state does not match completed prepared job"
        )
    downloaded = state.get("downloaded_artifacts")
    if not isinstance(downloaded, dict) or not downloaded:
        raise NameEmbeddingProtocolError("Embedding Batch has no downloaded artifacts")
    validated: dict[str, dict[str, object]] = {}
    for name, metadata in downloaded.items():
        if name not in {"output.jsonl", "error.jsonl"} or not isinstance(metadata, dict):
            raise NameEmbeddingProtocolError("Embedding Batch downloaded artifact entry is invalid")
        if set(metadata) != {"file_id", "sha256", "size"}:
            raise NameEmbeddingProtocolError("Embedding Batch downloaded artifact metadata is invalid")
        artifact_path = work_dir / name
        try:
            content = artifact_path.read_bytes()
        except OSError as exc:
            raise NameEmbeddingProtocolError(
                f"Embedding Batch downloaded artifact cannot be read: {name}"
            ) from exc
        if (
            not isinstance(metadata["file_id"], str)
            or not metadata["file_id"]
            or metadata["sha256"] != hashlib.sha256(content).hexdigest()
            or metadata["size"] != len(content)
        ):
            raise NameEmbeddingProtocolError(
                f"Embedding Batch downloaded artifact does not match state: {name}"
            )
        validated[name] = dict(metadata)
    return state, validated


def _parse_embedding_batch_response(
    row: Mapping[str, object], custom_id: str,
) -> EmbeddingResponse:
    if set(row) != {"id", "custom_id", "response", "error"}:
        raise NameEmbeddingProtocolError(f"{custom_id} Batch response row has invalid fields")
    if row["custom_id"] != custom_id:
        raise NameEmbeddingProtocolError(f"{custom_id} Batch response identity changed")
    if row["error"] is not None:
        raise EmbeddingApiError(
            f"{custom_id} provider error: "
            f"{json.dumps(row['error'], ensure_ascii=False, sort_keys=True)}"
        )
    response = row["response"]
    if not isinstance(response, Mapping):
        raise NameEmbeddingProtocolError(f"{custom_id} response must be an object")
    if set(response) != {"status_code", "request_id", "body"}:
        raise NameEmbeddingProtocolError(f"{custom_id} response has invalid fields")
    if response["status_code"] != 200:
        raise EmbeddingApiError(
            f"{custom_id} provider returned HTTP {response['status_code']}"
        )
    body = response["body"]
    if not isinstance(body, Mapping):
        raise NameEmbeddingProtocolError(f"{custom_id} response body must be an object")
    if set(body) not in ({"model", "data", "usage"}, {"object", "model", "data", "usage"}):
        raise NameEmbeddingProtocolError(f"{custom_id} response body has invalid fields")
    model = body["model"]
    data = body["data"]
    usage = body["usage"]
    if not isinstance(model, str) or not isinstance(data, list):
        raise NameEmbeddingProtocolError(f"{custom_id} response body has invalid model or data")
    items: list[EmbeddingResponseItem] = []
    for item in data:
        if not isinstance(item, Mapping) or set(item) not in (
            {"index", "embedding"}, {"object", "index", "embedding"},
        ):
            raise NameEmbeddingProtocolError(f"{custom_id} embedding item has invalid fields")
        items.append(EmbeddingResponseItem(item["index"], item["embedding"]))
    if usage is not None and (
        not isinstance(usage, Mapping)
        or any(type(value) is not int or value < 0 for value in usage.values())
        or any(not isinstance(name, str) or not name for name in usage)
    ):
        raise NameEmbeddingProtocolError(f"{custom_id} response usage is invalid")
    return EmbeddingResponse(
        model, tuple(items), dict(usage) if usage is not None else None
    )


def validate_prepared_embedding_batch(
    work_dir: Path,
    config: NameEmbeddingConfig,
) -> PreparedEmbeddingBatch:
    for name in PREPARED_FILES:
        if not (work_dir / name).is_file():
            raise FileNotFoundError(work_dir / name)
    input_text = (work_dir / "input.jsonl").read_text(encoding="utf-8")
    manifest_text = (work_dir / "manifest.jsonl").read_text(encoding="utf-8")
    prepared = _read_prepared(work_dir / "prepared.json")
    expected_fields = {
        "schema_version", "operation", "dataset", "language", "embedding_model",
        "endpoint", "completion_window", "request_size", "method_count",
        "unique_name_count", "request_count", "good_name_dir", "output_dir",
        "good_name_manifest_hash", "input_sha256", "manifest_sha256", "content_hash",
    }
    if set(prepared) != expected_fields:
        raise NameEmbeddingProtocolError("prepared Embedding Batch has invalid fields")
    content = {name: value for name, value in prepared.items() if name != "content_hash"}
    if prepared["content_hash"] != sha256_json(content):
        raise NameEmbeddingProtocolError("prepared Embedding Batch content hash does not match")
    expected_identity = {
        "schema_version": "1.0",
        "operation": "prepare_good_name_embedding_batch",
        "dataset": config.dataset,
        "language": config.language,
        "embedding_model": config.embedding_model,
        "endpoint": BATCH_ENDPOINT,
        "completion_window": COMPLETION_WINDOW,
        "good_name_dir": str(config.good_name_dir.resolve()),
        "output_dir": str(config.output_dir.resolve()),
    }
    for name, expected in expected_identity.items():
        if prepared.get(name) != expected:
            raise NameEmbeddingProtocolError(
                f"prepared Embedding Batch {name} does not match requested configuration"
            )
    if prepared["input_sha256"] != sha256_text(input_text):
        raise NameEmbeddingProtocolError("prepared input.jsonl hash does not match")
    if prepared["manifest_sha256"] != sha256_text(manifest_text):
        raise NameEmbeddingProtocolError("prepared manifest.jsonl hash does not match")
    requests = [dict(row) for row in read_jsonl(work_dir / "input.jsonl")]
    manifest = [dict(row) for row in read_jsonl(work_dir / "manifest.jsonl")]
    _validate_request_manifest(requests, manifest, config.embedding_model)
    if prepared["request_count"] != len(requests):
        raise NameEmbeddingProtocolError("prepared request count does not match input")
    if prepared["unique_name_count"] != sum(len(row["names"]) for row in manifest):
        raise NameEmbeddingProtocolError("prepared unique-name count does not match manifest")
    request_size = prepared["request_size"]
    method_count = prepared["method_count"]
    unique_name_count = prepared["unique_name_count"]
    request_count = prepared["request_count"]
    if any(type(value) is not int or value < 1 for value in (
        request_size, method_count, unique_name_count, request_count,
    )):
        raise NameEmbeddingProtocolError("prepared Embedding Batch counts must be positive integers")
    return PreparedEmbeddingBatch(
        config.dataset,
        config.language,
        config.embedding_model,
        request_size,
        method_count,
        unique_name_count,
        request_count,
        str(prepared["content_hash"]),
    )


def _validate_request_manifest(
    requests: list[dict[str, object]],
    manifest: list[dict[str, object]],
    embedding_model: str,
) -> None:
    if len(requests) != len(manifest) or not requests:
        raise NameEmbeddingProtocolError("Embedding Batch request and manifest counts differ")
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for index, (request, binding) in enumerate(zip(requests, manifest, strict=True)):
        custom_id = f"embedding-request-{index:06d}"
        body = request.get("body")
        names = body.get("input") if isinstance(body, dict) else None
        if request != {
            "custom_id": custom_id,
            "method": "POST",
            "url": BATCH_ENDPOINT,
            "body": {"model": embedding_model, "input": names},
        }:
            raise NameEmbeddingProtocolError(f"invalid Embedding Batch request: {custom_id}")
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name for name in names)
        ):
            raise NameEmbeddingProtocolError(f"invalid Embedding Batch names: {custom_id}")
        if binding != {
            "custom_id": custom_id,
            "request_index": index,
            "names": names,
            "model": embedding_model,
            "request_sha256": sha256_json(request),
        }:
            raise NameEmbeddingProtocolError(f"invalid Embedding Batch manifest: {custom_id}")
        if custom_id in seen_ids or any(name in seen_names for name in names):
            raise NameEmbeddingProtocolError("duplicate Embedding Batch custom ID or name")
        seen_ids.add(custom_id)
        seen_names.update(names)


def _read_prepared(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise NameEmbeddingProtocolError("prepared Embedding Batch cannot be read") from exc
    if not isinstance(value, dict):
        raise NameEmbeddingProtocolError("prepared Embedding Batch must be an object")
    return dict(value)


def _jsonl_text(rows: list[dict[str, object]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )


def _json_text(value: dict[str, object]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
