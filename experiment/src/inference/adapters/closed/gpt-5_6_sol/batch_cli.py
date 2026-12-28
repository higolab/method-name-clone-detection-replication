from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from lib.data import read_jsonl

from batch_core import (
    ADAPTER_ID,
    ADDITIONAL_CONDITIONS,
    PreparedBatch,
    batch_destination,
    merge_batch_output,
    prepare_batch,
    validate_prepared_records,
    write_prepared_batch,
)


ADAPTER_DIR = Path(__file__).resolve().parent
MODEL_OUTPUT_ROOT = ADAPTER_DIR.parents[4] / "output" / "inference" / ADAPTER_DIR.name
ADDITIONAL_MODEL_OUTPUT_ROOT = (
    ADAPTER_DIR.parents[4] / "output" / "additional" / "inference" / ADAPTER_DIR.name
)
BATCH_ENDPOINT = "/v1/responses"
RENAME_OUTPUT_ROOT = ADAPTER_DIR.parents[4] / "output" / "rename"
BATCH_ARTIFACTS = {
    "output.jsonl": "output_file_id",
    "error.jsonl": "error_file_id",
}
PREPARED_STATE_NAME = "prepared.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and manage explicit OpenAI Responses Batch jobs."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Prepare offline Batch work files.")
    prepare.add_argument("--prompts", type=Path, required=True)
    prepare.add_argument("--destination", type=Path, required=True)
    prepare.add_argument("--condition", required=True)
    prepare.add_argument("--work-dir", type=Path, required=True)

    submit = commands.add_parser("submit", help="Upload and create one paid Batch job.")
    submit.add_argument("--work-dir", type=Path, required=True)

    status = commands.add_parser("status", help="Retrieve Batch status without mutation.")
    status.add_argument("--batch-id", required=True)
    status.add_argument("--work-dir", type=Path, required=True)

    download = commands.add_parser(
        "download", help="Download Batch output and error JSONL files."
    )
    download.add_argument("--batch-id", required=True)
    download.add_argument("--work-dir", type=Path, required=True)

    merge = commands.add_parser(
        "merge", help="Merge downloaded responses into canonical legacy output."
    )
    merge.add_argument("--prompts", type=Path, required=True)
    merge.add_argument("--destination", type=Path, required=True)
    merge.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client: object | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    _validate_work_dir(args.work_dir)

    if args.command == "prepare":
        prompts = tuple(read_jsonl(args.prompts))
        output_root = _model_output_root(prompts, args.condition)
        _validate_destination(
            prompts,
            args.condition,
            args.destination,
            args.work_dir,
            output_root,
        )
        existing = (
            tuple(read_jsonl(args.destination)) if args.destination.is_file() else ()
        )
        prepared = prepare_batch(
            prompts,
            existing,
            _model_id(),
            args.condition,
        )
        prepared_scope = _prepared_scope(
            args.work_dir,
            args.destination,
            _model_id(),
            output_root,
        )
        prepared = _bind_prepared_batch(prepared, prepared_scope)
        input_path = args.work_dir / "input.jsonl"
        manifest_path = args.work_dir / "manifest.jsonl"
        prepared_state_path = args.work_dir / PREPARED_STATE_NAME
        old_input = input_path.read_bytes() if input_path.is_file() else None
        old_manifest = (
            manifest_path.read_bytes() if manifest_path.is_file() else None
        )
        old_prepared_state = (
            prepared_state_path.read_bytes()
            if prepared_state_path.is_file()
            else None
        )
        new_input = _jsonl_bytes(prepared.requests)
        new_manifest = _jsonl_bytes(prepared.manifest)
        new_prepared_state = _json_bytes(prepared_scope)
        if (
            old_input != new_input
            or old_manifest != new_manifest
            or old_prepared_state != new_prepared_state
        ):
            _invalidate_batch_artifacts(args.work_dir)
        write_prepared_batch(prepared, args.work_dir)
        _atomic_write_bytes(prepared_state_path, new_prepared_state)
        _print_json(prepared.summary())
        return 0

    if args.command == "submit":
        input_path = args.work_dir / "input.jsonl"
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        manifest_path = args.work_dir / "manifest.jsonl"
        requests = tuple(read_jsonl(input_path))
        manifest = tuple(read_jsonl(manifest_path))
        prepared_scope = _validated_prepared_scope(args.work_dir)
        validate_prepared_records(
            requests,
            manifest,
            _model_id(),
            _manifest_binding(prepared_scope),
        )
        if input_path.stat().st_size == 0:
            raise ValueError("prepared Batch input is empty")
        api = client or _load_client()
        with input_path.open("rb") as stream:
            uploaded = api.files.create(file=stream, purpose="batch")
        input_file_id = _required_string(uploaded, "id")
        batch = api.batches.create(
            input_file_id=input_file_id,
            endpoint=BATCH_ENDPOINT,
            completion_window="24h",
        )
        state = _batch_state(batch)
        if state["endpoint"] != BATCH_ENDPOINT:
            raise ValueError("created Batch endpoint does not match /v1/responses")
        if state["input_file_id"] != input_file_id:
            raise ValueError("created Batch input_file_id does not match uploaded file")
        state.update(_prepared_hashes(args.work_dir))
        _atomic_write_json(args.work_dir / "batch.json", state)
        _print_json(state)
        return 0

    if args.command == "status":
        saved = _validated_saved_batch_state(args.work_dir)
        if saved["id"] != args.batch_id:
            raise ValueError("requested Batch id does not match saved Batch id")
        api = client or _load_client()
        state = _validated_remote_batch(
            saved, api.batches.retrieve(args.batch_id)
        )
        _print_json(state)
        return 0

    if args.command == "download":
        saved = _validated_saved_batch_state(args.work_dir)
        if saved["id"] != args.batch_id:
            raise ValueError("requested Batch id does not match saved Batch id")
        api = client or _load_client()
        batch = api.batches.retrieve(args.batch_id)
        state = _validated_remote_batch(saved, batch)
        output_file_id = state.get("output_file_id")
        error_file_id = state.get("error_file_id")
        if not output_file_id and not error_file_id:
            raise ValueError("Batch has no downloadable output or error file")
        output = (
            _content_bytes(api.files.content(output_file_id))
            if output_file_id
            else b""
        )
        errors = (
            _content_bytes(api.files.content(error_file_id))
            if error_file_id
            else b""
        )
        state = {**saved, **state}
        state["downloaded_artifacts"] = _write_downloaded_artifacts(
            args.work_dir,
            state,
            {"output.jsonl": output, "error.jsonl": errors},
        )
        _atomic_write_json(args.work_dir / "batch.json", state)
        _print_json(state)
        return 0

    if args.command == "merge":
        prompts = tuple(read_jsonl(args.prompts))
        condition = _prompt_condition(prompts)
        output_root = _model_output_root(prompts, condition)
        _validate_destination(
            prompts,
            condition,
            args.destination,
            args.work_dir,
            output_root,
        )
        input_path = args.work_dir / "input.jsonl"
        manifest_path = args.work_dir / "manifest.jsonl"
        output_path = args.work_dir / "output.jsonl"
        error_path = args.work_dir / "error.jsonl"
        requests = tuple(read_jsonl(input_path))
        manifest = tuple(read_jsonl(manifest_path))
        prepared_scope = _validated_prepared_scope(args.work_dir)
        if prepared_scope["destination"] != str(args.destination.resolve(strict=False)):
            raise ValueError("merge destination does not match prepared destination")
        validate_prepared_records(
            requests,
            manifest,
            _model_id(),
            _manifest_binding(prepared_scope),
        )
        has_artifacts = output_path.is_file() or error_path.is_file()
        if manifest or has_artifacts:
            saved = _validated_saved_batch_state(args.work_dir)
            if has_artifacts or "downloaded_artifacts" in saved:
                _validate_downloaded_artifacts(args.work_dir, saved)
        responses = (
            tuple(read_jsonl(output_path)) if output_path.is_file() else ()
        ) + (
            tuple(read_jsonl(error_path)) if error_path.is_file() else ()
        )
        existing = (
            tuple(read_jsonl(args.destination)) if args.destination.is_file() else ()
        )
        summary = merge_batch_output(
            manifest,
            responses,
            existing,
            args.destination,
            prompts,
            _model_id(),
        )
        _print_json(asdict(summary))
        return 1 if (
            summary.existing_result_errors
            or summary.response_errors
            or summary.missing_responses
            or summary.unwritten
        ) else 0

    raise AssertionError(f"unhandled command: {args.command}")


def _model_id() -> str:
    model = os.environ.get("OPENAI_MODEL", "").strip()
    if not model:
        raise RuntimeError("OPENAI_MODEL is not set")
    return model


def _load_client() -> object:
    from openai import OpenAI

    return OpenAI()


def _batch_state(batch: object) -> dict[str, object]:
    return {
        "id": _required_string(batch, "id"),
        "status": _value(batch, "status"),
        "endpoint": _required_string(batch, "endpoint"),
        "input_file_id": _required_string(batch, "input_file_id"),
        "output_file_id": _value(batch, "output_file_id"),
        "error_file_id": _value(batch, "error_file_id"),
    }


def _prepared_hashes(work_dir: Path) -> dict[str, str]:
    paths = {
        "prepared_input_sha256": work_dir / "input.jsonl",
        "prepared_manifest_sha256": work_dir / "manifest.jsonl",
        "prepared_state_sha256": work_dir / PREPARED_STATE_NAME,
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
    }


def _saved_batch_state(work_dir: Path) -> dict[str, object]:
    path = work_dir / "batch.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid saved Batch state: {path}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"saved Batch state must be an object: {path}")
    state = dict(value)
    _required_string(state, "id")
    return state


def _validated_saved_batch_state(work_dir: Path) -> dict[str, object]:
    _validated_prepared_scope(work_dir)
    state = _saved_batch_state(work_dir)
    if _required_string(state, "endpoint") != BATCH_ENDPOINT:
        raise ValueError("saved Batch endpoint does not match /v1/responses")
    _required_string(state, "input_file_id")
    current_hashes = _prepared_hashes(work_dir)
    for name, expected in current_hashes.items():
        if state.get(name) != expected:
            raise ValueError(f"saved Batch {name} does not match prepared files")
    return state


def _validated_remote_batch(
    saved: Mapping[str, object], batch: object
) -> dict[str, object]:
    state = _batch_state(batch)
    for name in ("id", "input_file_id", "endpoint"):
        if state[name] != saved[name]:
            raise ValueError(
                f"retrieved Batch {name} does not match saved Batch {name}"
            )
    if state["endpoint"] != BATCH_ENDPOINT:
        raise ValueError("retrieved Batch endpoint does not match /v1/responses")
    return state


def _required_string(value: object, name: str) -> str:
    result = _value(value, name)
    if not isinstance(result, str) or not result:
        raise ValueError(f"OpenAI object has no {name}")
    return result


def _value(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _content_bytes(content: object) -> bytes:
    if isinstance(content, bytes):
        return content
    raw = getattr(content, "content", None)
    if isinstance(raw, bytes):
        return raw
    response = getattr(content, "response", None)
    raw = getattr(response, "content", None)
    if isinstance(raw, bytes):
        return raw
    read = getattr(content, "read", None)
    if callable(read):
        raw = read()
        if isinstance(raw, bytes):
            return raw
    raise TypeError("OpenAI file content did not provide bytes")


def _write_downloaded_artifacts(
    work_dir: Path,
    state: Mapping[str, object],
    payloads: Mapping[str, bytes],
) -> dict[str, object]:
    artifacts: dict[str, object] = {}
    for name, state_key in BATCH_ARTIFACTS.items():
        file_id = state.get(state_key)
        path = work_dir / name
        if file_id is None:
            path.unlink(missing_ok=True)
            metadata = {
                "present": False,
                "file_id": None,
                "sha256": None,
            }
        else:
            if not isinstance(file_id, str) or not file_id:
                raise ValueError(f"downloaded artifact {name} has invalid file id")
            payload = payloads[name]
            _atomic_write_bytes(path, payload)
            metadata = {
                "present": True,
                "file_id": file_id,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        artifacts[name] = metadata
    return artifacts


def _validate_downloaded_artifacts(
    work_dir: Path,
    state: Mapping[str, object],
) -> None:
    artifacts = state.get("downloaded_artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(BATCH_ARTIFACTS):
        raise ValueError("downloaded artifact provenance is missing or incomplete")
    for name, state_key in BATCH_ARTIFACTS.items():
        item = artifacts[name]
        if not isinstance(item, Mapping):
            raise ValueError(f"downloaded artifact {name} provenance is invalid")
        present = item.get("present")
        file_id = item.get("file_id")
        expected_sha256 = item.get("sha256")
        expected_file_id = state.get(state_key)
        path = work_dir / name
        if type(present) is not bool:
            raise ValueError(f"downloaded artifact {name} presence is invalid")
        if present:
            if not isinstance(file_id, str) or file_id != expected_file_id:
                raise ValueError(f"downloaded artifact {name} provenance mismatch")
            if not path.is_file():
                raise ValueError(f"downloaded artifact {name} presence mismatch")
            actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            if not isinstance(expected_sha256, str) or actual_sha256 != expected_sha256:
                raise ValueError(f"downloaded artifact {name} sha256 mismatch")
            continue
        if file_id is not None or expected_sha256 is not None:
            raise ValueError(f"downloaded artifact {name} absence is invalid")
        if expected_file_id is not None:
            raise ValueError(f"downloaded artifact {name} provenance mismatch")
        if path.exists():
            raise ValueError(f"downloaded artifact {name} presence mismatch")


def _model_output_root(
    prompts: Sequence[Mapping[str, object]], condition: str
) -> Path:
    tasks = {prompt.get("task") for prompt in prompts}
    if not tasks:
        raise ValueError("current prompts must not be empty")
    if len(tasks) != 1:
        raise ValueError("all prompts must have the same task")
    task = next(iter(tasks))
    if task == "method_naming":
        if condition != "mask":
            raise ValueError("method_naming output requires mask condition")
        selected = RENAME_OUTPUT_ROOT
    elif task == "clone_detection":
        selected = (
            ADDITIONAL_MODEL_OUTPUT_ROOT
            if condition in ADDITIONAL_CONDITIONS
            else MODEL_OUTPUT_ROOT
        )
    else:
        raise ValueError(f"unsupported task: {task}")
    return selected.resolve(strict=False)


def _validate_destination(
    prompts: Sequence[Mapping[str, object]],
    condition: str,
    destination: Path,
    work_dir: Path,
    output_root: Path,
) -> None:
    _validate_work_dir(work_dir)
    normalized = destination.resolve(strict=False)
    for prompt in prompts:
        expected = batch_destination(prompt, condition)
        bound = (output_root / expected).resolve(strict=False)
        if normalized != bound:
            raise ValueError(
                f"destination {destination} does not match prepared GPT model output "
                f"destination {bound}"
            )

def _validate_work_dir(work_dir: Path) -> Path:
    normalized = work_dir.resolve(strict=False)
    batch_root = (ADAPTER_DIR / ".batch").resolve(strict=False)
    try:
        normalized.relative_to(batch_root)
    except ValueError as error:
        raise ValueError(
            f"Batch work directory {work_dir} must be under {batch_root}"
        ) from error
    if normalized == batch_root:
        raise ValueError("Batch work directory must name a child below .batch")
    return normalized


def _prepared_scope(
    work_dir: Path,
    destination: Path,
    model: str,
    output_root: Path,
) -> dict[str, object]:
    normalized_work_dir = _validate_work_dir(work_dir)
    normalized_adapter = ADAPTER_DIR.resolve(strict=False)
    normalized_output_root = output_root.resolve(strict=False)
    normalized_destination = destination.resolve(strict=False)
    try:
        destination_path = normalized_destination.relative_to(normalized_output_root)
    except ValueError as error:
        raise ValueError("destination must be under the GPT model output root") from error
    return {
        "version": 2,
        "adapter": ADAPTER_ID,
        "adapter_dir": str(normalized_adapter),
        "work_dir": str(normalized_work_dir),
        "model": model,
        "output_root": str(normalized_output_root),
        "destination": str(normalized_destination),
        "path": destination_path.as_posix(),
    }


def _manifest_binding(scope: Mapping[str, object]) -> dict[str, object]:
    return {
        name: scope[name]
        for name in (
            "adapter",
            "adapter_dir",
            "work_dir",
            "model",
            "output_root",
            "destination",
            "path",
        )
    }


def _bind_prepared_batch(
    prepared: PreparedBatch,
    scope: Mapping[str, object],
) -> PreparedBatch:
    binding = _manifest_binding(scope)
    return PreparedBatch(
        requests=prepared.requests,
        manifest=tuple(
            {**item, "destination_binding": dict(binding)}
            for item in prepared.manifest
        ),
        reused_ids=prepared.reused_ids,
        prompt_mismatch_ids=prepared.prompt_mismatch_ids,
        existing_not_in_current_prompt_ids=(
            prepared.existing_not_in_current_prompt_ids
        ),
    )


def _validated_prepared_scope(work_dir: Path) -> dict[str, object]:
    normalized_work_dir = _validate_work_dir(work_dir)
    path = work_dir / PREPARED_STATE_NAME
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid prepared state: {path}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"prepared state must be an object: {path}")
    scope = dict(value)
    model = _model_id()
    expected = {
        "version": 2,
        "adapter": ADAPTER_ID,
        "adapter_dir": str(ADAPTER_DIR.resolve(strict=False)),
        "work_dir": str(normalized_work_dir),
        "model": model,
    }
    for name, expected_value in expected.items():
        if scope.get(name) != expected_value:
            raise ValueError(f"prepared {name} does not match current work directory")
    output_root = scope.get("output_root")
    allowed_output_roots = {
        str(MODEL_OUTPUT_ROOT.resolve(strict=False)),
        str(ADDITIONAL_MODEL_OUTPUT_ROOT.resolve(strict=False)),
        str(RENAME_OUTPUT_ROOT.resolve(strict=False)),
    }
    if not isinstance(output_root, str) or output_root not in allowed_output_roots:
        raise ValueError("prepared output_root is not a declared GPT output root")
    normalized_output_root = Path(output_root)
    destination = scope.get("destination")
    destination_path = scope.get("path")
    if not isinstance(destination, str) or not isinstance(destination_path, str):
        raise ValueError("prepared destination binding is invalid")
    expected_destination = (normalized_output_root / destination_path).resolve(strict=False)
    if str(expected_destination) != destination:
        raise ValueError("prepared destination does not match GPT model output root")
    return scope


def _prompt_condition(prompts: Sequence[Mapping[str, object]]) -> str:
    if not prompts:
        raise ValueError("current prompts must not be empty")
    metadata = prompts[0].get("metadata")
    condition = metadata.get("condition") if isinstance(metadata, Mapping) else None
    if not isinstance(condition, str) or not condition:
        raise ValueError("prompt condition must be a non-empty string")
    return condition


def _jsonl_bytes(records: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(
        (
            json.dumps(
                dict(record),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for record in records
    )


def _json_bytes(value: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _invalidate_batch_artifacts(work_dir: Path) -> None:
    for name in ("batch.json", "output.jsonl", "error.jsonl"):
        (work_dir / name).unlink(missing_ok=True)


def _atomic_write_json(path: Path, value: Mapping[str, object]) -> None:
    payload = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(path, payload)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _print_json(value: Mapping[str, object]) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
