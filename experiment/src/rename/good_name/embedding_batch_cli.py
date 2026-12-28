from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from uuid import uuid4

from .embedding_artifacts import NameEmbeddingConfig
from .embedding_batch_core import (
    BATCH_ENDPOINT,
    COMPLETION_WINDOW,
    merge_embedding_batch,
    prepare_embedding_batch,
    validate_prepared_embedding_batch,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and manage isolated OpenAI Embeddings Batch jobs."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--language", required=True)
    prepare.add_argument("--embedding-model", required=True)
    prepare.add_argument("--good-name-dir", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--work-dir", type=Path, required=True)
    prepare.add_argument("--request-size", type=int, default=128)
    for command in ("submit", "status", "download", "merge"):
        item = commands.add_parser(command)
        item.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client: object | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        prepared = prepare_embedding_batch(
            NameEmbeddingConfig(
                args.dataset,
                args.language,
                args.embedding_model,
                args.good_name_dir,
                args.output_dir,
            ),
            args.work_dir,
            request_size=args.request_size,
        )
        _print_json({
            "dataset": prepared.dataset,
            "language": prepared.language,
            "embedding_model": prepared.embedding_model,
            "method_count": prepared.method_count,
            "unique_name_count": prepared.unique_name_count,
            "request_count": prepared.request_count,
            "prepared_hash": prepared.prepared_hash,
        })
        return 0

    config = _config_from_prepared(args.work_dir)
    prepared = validate_prepared_embedding_batch(args.work_dir, config)
    if args.command == "merge":
        result = merge_embedding_batch(config, args.work_dir)
        _print_json({
            "dataset": config.dataset,
            "language": config.language,
            "embedding_model": config.embedding_model,
            "success_count": result.success_count,
            "error_count": result.error_count,
            "output_dir": str(result.output_dir),
        })
        return 0
    state_path = args.work_dir / "batch.json"
    if args.command == "submit":
        if state_path.exists():
            raise ValueError(f"Embedding Batch state already exists: {state_path}")
        input_path = args.work_dir / "input.jsonl"
        if input_path.stat().st_size == 0:
            raise ValueError("prepared Embedding Batch input is empty")
        api = client or _load_client()
        with input_path.open("rb") as stream:
            uploaded = api.files.create(file=stream, purpose="batch")
        input_file_id = _required_string(uploaded, "id")
        batch = api.batches.create(
            input_file_id=input_file_id,
            endpoint=BATCH_ENDPOINT,
            completion_window=COMPLETION_WINDOW,
        )
        state = _batch_state(batch)
        if state["endpoint"] != BATCH_ENDPOINT:
            raise ValueError("created Batch endpoint does not match /v1/embeddings")
        if state["input_file_id"] != input_file_id:
            raise ValueError("created Batch input file does not match uploaded file")
        state["prepared_hash"] = prepared.prepared_hash
        state["prepared_input_sha256"] = _file_sha256(input_path)
        state["prepared_manifest_sha256"] = _file_sha256(
            args.work_dir / "manifest.jsonl"
        )
        _atomic_write_json(state_path, state)
        _print_json(state)
        return 0

    saved = _validated_saved_state(args.work_dir, prepared.prepared_hash)
    api = client or _load_client()
    remote = _validated_remote(saved, api.batches.retrieve(saved["id"]))
    if args.command == "status":
        _print_json(remote)
        return 0

    if args.command == "download":
        output_file_id = remote.get("output_file_id")
        error_file_id = remote.get("error_file_id")
        if not output_file_id and not error_file_id:
            raise ValueError("Embedding Batch has no downloadable output or error file")
        payloads: dict[str, tuple[str, bytes]] = {}
        if output_file_id:
            payloads["output.jsonl"] = (
                str(output_file_id),
                _content_bytes(api.files.content(str(output_file_id))),
            )
        if error_file_id:
            payloads["error.jsonl"] = (
                str(error_file_id),
                _content_bytes(api.files.content(str(error_file_id))),
            )
        for name in ("output.jsonl", "error.jsonl"):
            if name not in payloads and (args.work_dir / name).exists():
                raise ValueError(f"stale downloaded Embedding Batch artifact exists: {name}")
        downloaded: dict[str, dict[str, object]] = {}
        for name, (file_id, content) in payloads.items():
            _atomic_write_bytes(args.work_dir / name, content)
            downloaded[name] = {
                "file_id": file_id,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size": len(content),
            }
        updated = {**saved, **remote, "downloaded_artifacts": downloaded}
        _atomic_write_json(state_path, updated)
        _print_json(updated)
        return 0

    raise AssertionError(f"unhandled command: {args.command}")


def _config_from_prepared(work_dir: Path) -> NameEmbeddingConfig:
    path = work_dir / "prepared.json"
    try:
        prepared = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read prepared Embedding Batch state: {path}") from exc
    if not isinstance(prepared, Mapping):
        raise ValueError(f"prepared Embedding Batch state must be an object: {path}")
    return NameEmbeddingConfig(
        _mapping_string(prepared, "dataset"),
        _mapping_string(prepared, "language"),
        _mapping_string(prepared, "embedding_model"),
        Path(_mapping_string(prepared, "good_name_dir")),
        Path(_mapping_string(prepared, "output_dir")),
    )


def _validated_saved_state(work_dir: Path, prepared_hash: str) -> dict[str, object]:
    path = work_dir / "batch.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read saved Embedding Batch state: {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("saved Embedding Batch state must be an object")
    state = dict(value)
    if _mapping_string(state, "endpoint") != BATCH_ENDPOINT:
        raise ValueError("saved Batch endpoint does not match /v1/embeddings")
    _mapping_string(state, "id")
    _mapping_string(state, "input_file_id")
    if state.get("prepared_hash") != prepared_hash:
        raise ValueError("saved Batch prepared hash does not match prepared files")
    hashes = {
        "prepared_input_sha256": _file_sha256(work_dir / "input.jsonl"),
        "prepared_manifest_sha256": _file_sha256(work_dir / "manifest.jsonl"),
    }
    for name, expected in hashes.items():
        if state.get(name) != expected:
            raise ValueError(f"saved Batch {name} does not match prepared files")
    return state


def _validated_remote(
    saved: Mapping[str, object],
    remote_batch: object,
) -> dict[str, object]:
    remote = _batch_state(remote_batch)
    for name in ("id", "endpoint", "input_file_id"):
        if remote[name] != saved[name]:
            raise ValueError(f"retrieved Batch {name} does not match saved state")
    if remote["endpoint"] != BATCH_ENDPOINT:
        raise ValueError("retrieved Batch endpoint does not match /v1/embeddings")
    return remote


def _batch_state(batch: object) -> dict[str, object]:
    return {
        "id": _required_string(batch, "id"),
        "status": _value(batch, "status"),
        "endpoint": _required_string(batch, "endpoint"),
        "input_file_id": _required_string(batch, "input_file_id"),
        "output_file_id": _value(batch, "output_file_id"),
        "error_file_id": _value(batch, "error_file_id"),
    }


def _load_client() -> object:
    from openai import OpenAI

    return OpenAI()


def _mapping_string(value: Mapping[str, object], name: str) -> str:
    result = value.get(name)
    if not isinstance(result, str) or not result:
        raise ValueError(f"Embedding Batch state has no non-empty {name}")
    return result


def _required_string(value: object, name: str) -> str:
    result = _value(value, name)
    if not isinstance(result, str) or not result:
        raise ValueError(f"OpenAI object has no non-empty {name}")
    return result


def _value(value: object, name: str) -> object:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _content_bytes(content: object) -> bytes:
    if isinstance(content, bytes):
        return content
    raw = getattr(content, "content", None)
    if isinstance(raw, bytes):
        return raw
    read = getattr(content, "read", None)
    if callable(read):
        raw = read()
        if isinstance(raw, bytes):
            return raw
    raise TypeError("OpenAI file content did not provide bytes")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, value: Mapping[str, object]) -> None:
    _atomic_write_bytes(
        path,
        (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(),
    )


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex}")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _print_json(value: Mapping[str, object]) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
