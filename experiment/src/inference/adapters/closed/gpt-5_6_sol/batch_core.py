from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from inference.adapters.runtime.config import LLM_GENERATION_CONFIG
from inference.adapters.runtime.results import (
    canonical_experiment_id,
    canonical_reused_result,
    index_existing_results,
    legacy_result_payload,
    prompt_messages,
    select_pending_prompts,
    validate_existing_success_result,
    valid_result,
)
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from lib.data import write_jsonl


ADAPTER_ID = "closed/gpt-5_6_sol"
MODEL_PATH = "openai:responses"
ADDITIONAL_CONDITIONS = frozenset(
    {
        "name_only",
        "pair_level_shuffled_good_name",
        "similar_but_wrong_name",
    }
)


@dataclass(frozen=True)
class MergeSummary:
    input_prompts: int
    written: int
    reused: int
    succeeded: int
    existing_result_errors: int
    response_errors: int
    missing_responses: int
    unwritten: int
    existing_not_in_current_prompts: int
    existing_not_in_current_prompt_ids: tuple[str, ...]


@dataclass(frozen=True)
class PreparedBatch:
    requests: tuple[dict[str, object], ...]
    manifest: tuple[dict[str, object], ...]
    reused_ids: tuple[str, ...]
    prompt_mismatch_ids: tuple[str, ...]
    existing_not_in_current_prompt_ids: tuple[str, ...]

    def summary(self) -> dict[str, object]:
        return {
            "requests": len(self.requests),
            "reused": len(self.reused_ids),
            "prompt_mismatches": len(self.prompt_mismatch_ids),
            "existing_not_in_current_prompts": len(
                self.existing_not_in_current_prompt_ids
            ),
            "existing_not_in_current_prompt_ids": list(
                self.existing_not_in_current_prompt_ids
            ),
        }


def batch_destination(prompt: Mapping[str, object], condition: str) -> str:
    return _destination(prompt, condition)


def batch_request(prompt: Mapping[str, object], model: str) -> dict[str, object]:
    generation_config = _fixed_generation_config(prompt)
    return {
        "custom_id": str(prompt["id"]),
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "input": prompt["input"],
            "max_output_tokens": generation_config.max_new_tokens,
            "reasoning": {"effort": "none"},
        },
    }


def prepare_batch(
    prompts: Iterable[dict[str, object]],
    existing: Iterable[dict[str, object]],
    model: str,
    condition: str,
) -> PreparedBatch:
    current = tuple(_prompt_with_experiment_id(prompt) for prompt in prompts)
    _prompt_custom_ids(current)
    existing_by_id = index_existing_results(existing, condition)
    current_ids = {
        canonical_experiment_id(prompt, condition) for prompt in current
    }
    existing_not_in_current_prompt_ids = tuple(
        sorted(set(existing_by_id) - current_ids)
    )
    if not current:
        return PreparedBatch(
            (), (), (), (), existing_not_in_current_prompt_ids
        )

    task = _task(current[0])
    for prompt in current:
        _fixed_generation_config(prompt)
        if _task(prompt) != task:
            raise ValueError("all prompts in a prepared batch must have the same task")
        metadata = prompt["metadata"]
        prompt_condition = metadata.get("condition")
        if prompt_condition != condition:
            raise ValueError(
                f"prompt condition {prompt_condition!r} does not match "
                f"requested condition {condition!r}"
            )

    _validate_unique_experiment_ids(current, condition)
    selection = select_pending_prompts(
        current,
        existing_by_id,
        condition,
        task,
        model,
        MODEL_PATH,
    )
    requests = tuple(batch_request(prompt, model) for prompt in selection.pending)
    manifest = tuple(
        _manifest_record(prompt, condition, model) for prompt in selection.pending
    )
    return PreparedBatch(
        requests=requests,
        manifest=manifest,
        reused_ids=tuple(
            canonical_experiment_id(record, condition) for record in selection.reused
        ),
        prompt_mismatch_ids=selection.prompt_mismatches,
        existing_not_in_current_prompt_ids=existing_not_in_current_prompt_ids,
    )


def write_prepared_batch(prepared: PreparedBatch, work_dir: Path) -> None:
    validate_prepared_records(prepared.requests, prepared.manifest)

    work_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(work_dir / "input.jsonl", prepared.requests)
    write_jsonl(work_dir / "manifest.jsonl", prepared.manifest)
    (work_dir / "summary.json").write_text(
        json.dumps(prepared.summary(), ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_prepared_records(
    requests: Iterable[Mapping[str, object]],
    manifest: Iterable[Mapping[str, object]],
    expected_model: str | None = None,
    expected_binding: Mapping[str, object] | None = None,
) -> None:
    request_rows = tuple(dict(item) for item in requests)
    manifest_rows = tuple(dict(item) for item in manifest)
    request_ids = _custom_ids(request_rows)
    manifest_ids = _custom_ids(manifest_rows)
    if request_ids != manifest_ids:
        raise ValueError("input and manifest custom_id order must match")
    for request, item in zip(request_rows, manifest_rows, strict=True):
        model = item.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("manifest model must be a non-empty string")
        if expected_model is not None and model != expected_model:
            raise ValueError(
                f"manifest model {model!r} does not match fixed model {expected_model!r}"
            )
        destination = item.get("destination")
        base_binding = {
            "adapter": ADAPTER_ID,
            "path": destination,
        }
        binding = item.get("destination_binding")
        binding_matches = (
            binding == expected_binding
            if expected_binding is not None
            else isinstance(binding, Mapping)
            and all(binding.get(name) == value for name, value in base_binding.items())
        )
        if not binding_matches:
            raise ValueError(
                f"manifest custom_id {item['custom_id']} has mismatched adapter "
                "destination binding"
            )
        expected = {
            "custom_id": item["custom_id"],
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": model,
                "input": item.get("prompt"),
                "max_output_tokens": LLM_GENERATION_CONFIG.max_new_tokens,
                "reasoning": {"effort": "none"},
            },
        }
        if request != expected:
            raise ValueError(
                f"input custom_id {item['custom_id']} does not match manifest"
            )


def response_text(body: Mapping[str, object]) -> str:
    parts: list[str] = []
    outputs = body.get("output")
    if not isinstance(outputs, list):
        raise ValueError("Batch response has no output_text")
    for output in outputs:
        if not isinstance(output, Mapping):
            continue
        contents = output.get("content")
        if not isinstance(contents, list):
            continue
        for content in contents:
            if not isinstance(content, Mapping) or content.get("type") != "output_text":
                continue
            text = content.get("text")
            if not isinstance(text, str):
                raise ValueError("Batch response output_text must be a string")
            parts.append(text)
    if not parts:
        raise ValueError("Batch response has no output_text")
    return "".join(parts)


def merge_batch_output(
    manifest: Iterable[Mapping[str, object]],
    responses: Iterable[Mapping[str, object]],
    existing: Iterable[dict[str, object]],
    destination: Path,
    current_prompts: Iterable[dict[str, object]],
    model: str,
) -> MergeSummary:
    prompts = tuple(_prompt_with_experiment_id(prompt) for prompt in current_prompts)
    if not prompts:
        raise ValueError("current prompts must not be empty")
    prompt_custom_ids = _prompt_custom_ids(prompts)

    task = _task(prompts[0])
    prompt_metadata = prompts[0]["metadata"]
    if not isinstance(prompt_metadata, Mapping):
        raise ValueError("prompt metadata must be an object")
    condition = prompt_metadata.get("condition")
    if not isinstance(condition, str) or not condition:
        raise ValueError("prompt condition must be a non-empty string")
    expected_destination = _destination(prompts[0], condition)
    if not _path_ends_with(destination, expected_destination):
        raise ValueError(
            f"destination {destination} does not match expected {expected_destination}"
        )

    prompt_by_custom_id = dict(zip(prompt_custom_ids, prompts, strict=True))
    for prompt in prompts:
        if _task(prompt) != task:
            raise ValueError("all current prompts must have the same task")
        metadata = prompt["metadata"]
        if not isinstance(metadata, Mapping) or metadata.get("condition") != condition:
            raise ValueError("all current prompts must have the same condition")
        if _destination(prompt, condition) != expected_destination:
            raise ValueError("all current prompts must have the same destination")

    _validate_unique_experiment_ids(prompts, condition)
    manifest_rows = tuple(dict(item) for item in manifest)
    manifest_ids = _custom_ids(manifest_rows)
    manifest_by_custom_id = dict(zip(manifest_ids, manifest_rows, strict=True))
    for custom_id, item in manifest_by_custom_id.items():
        prompt = prompt_by_custom_id.get(custom_id)
        if prompt is None:
            raise ValueError(f"manifest has unknown custom_id: {custom_id}")
        expected = {
            "experiment_id": canonical_experiment_id(prompt, condition),
            "task": task,
            "condition": condition,
            "prompt": prompt["input"],
            "destination": expected_destination,
        }
        for name, value in expected.items():
            if item.get(name) != value:
                raise ValueError(
                    f"manifest custom_id {custom_id} has mismatched {name}"
                )
        manifest_model = item.get("model")
        if manifest_model != model:
            raise ValueError(f"manifest custom_id {custom_id} has mismatched model")
        binding = item.get("destination_binding")
        if not isinstance(binding, Mapping) or any(
            binding.get(name) != value
            for name, value in {
                "adapter": ADAPTER_ID,
                "path": expected_destination,
            }.items()
        ):
            raise ValueError(
                f"manifest custom_id {custom_id} has mismatched destination_binding"
            )

    response_rows = tuple(dict(item) for item in responses)
    response_ids = _custom_ids(response_rows)
    response_by_custom_id = dict(zip(response_ids, response_rows, strict=True))
    for custom_id in response_ids:
        if custom_id not in manifest_by_custom_id:
            raise ValueError(f"Batch response has unknown custom_id: {custom_id}")

    successful_by_custom_id: dict[str, dict[str, object]] = {}
    errors: list[dict[str, object]] = []
    existing_by_id: dict[str, tuple[int, dict[str, object]]] = {}
    invalid_existing_ids: set[str] = set()
    existing_result_errors = 0
    for record_index, record in enumerate(existing, start=1):
        experiment_id: str | None = None
        try:
            experiment_id = canonical_experiment_id(record, condition)
            validate_existing_success_result(
                record,
                condition,
                task,
                model,
                MODEL_PATH,
            )
            if (
                experiment_id in existing_by_id
                or experiment_id in invalid_existing_ids
            ):
                existing_by_id.pop(experiment_id, None)
                invalid_existing_ids.add(experiment_id)
                raise ValueError(f"duplicate existing result: {experiment_id}")
            existing_by_id[experiment_id] = (record_index, dict(record))
        except Exception as exc:
            if experiment_id is not None:
                existing_by_id.pop(experiment_id, None)
                invalid_existing_ids.add(experiment_id)
            existing_result_errors += 1
            errors.append(
                _existing_result_error(record, condition, task, record_index, exc)
            )
    response_errors = 0
    for custom_id, response in response_by_custom_id.items():
        manifest_row = manifest_by_custom_id[custom_id]
        try:
            decoded = _decode_response(
                response,
                manifest_row,
                prompt_by_custom_id[custom_id],
            )
        except Exception as exc:
            response_errors += 1
            errors.append(_batch_error(
                custom_id,
                manifest_row,
                prompt_by_custom_id[custom_id],
                "decode_batch_response",
                "invalid_batch_response",
                exc,
            ))
            continue
        successful_by_custom_id[custom_id] = decoded

    current_experiment_ids = {
        canonical_experiment_id(prompt, condition) for prompt in prompts
    }
    existing_not_in_current_prompt_ids = tuple(
        sorted(set(existing_by_id) - current_experiment_ids)
    )

    for custom_id in manifest_ids:
        if custom_id not in response_by_custom_id:
            prompt_metadata = prompt_by_custom_id[custom_id]["metadata"]
            if not isinstance(prompt_metadata, Mapping):
                raise ValueError("prompt metadata must be an object")
            errors.append({
                "schema_version": "1.0",
                "custom_id": custom_id,
                "experiment_id": manifest_by_custom_id[custom_id]["experiment_id"],
                "task": manifest_by_custom_id[custom_id]["task"],
                "condition": manifest_by_custom_id[custom_id]["condition"],
                "dataset": prompt_metadata["dataset"],
                "language": prompt_metadata["language"],
                "operation": "match_batch_response",
                "error_category": "missing_batch_response",
                "error_type": "MissingBatchResponse",
                "error": "no downloaded Batch API response exists for this request",
            })

    candidate: list[dict[str, object]] = []
    reused = 0
    unwritten = 0
    for custom_id, prompt in zip(prompt_custom_ids, prompts, strict=True):
        completed = successful_by_custom_id.get(custom_id)
        if completed is not None:
            candidate.append(completed)
            continue
        experiment_id = canonical_experiment_id(prompt, condition)
        existing_item = existing_by_id.get(experiment_id)
        normalized_old = None
        if existing_item is not None:
            existing_record_index, old = existing_item
            try:
                if prompt_messages(old) == prompt["input"]:
                    normalized_old = canonical_reused_result(
                        old,
                        prompt,
                        condition,
                        task,
                        model,
                        MODEL_PATH,
                    )
                    reused_text = normalized_old["text"]
                    assert isinstance(reused_text, str)
                    normalized_old["text"] = reused_text.strip()
            except Exception as exc:
                existing_result_errors += 1
                errors.append(
                    _existing_result_error(
                        old,
                        condition,
                        task,
                        existing_record_index,
                        exc,
                    )
                )
        if normalized_old is not None:
            candidate.append(normalized_old)
            reused += 1
        else:
            unwritten += 1

    index_existing_results(candidate, condition)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    write_jsonl(temporary, candidate)
    temporary.replace(destination)
    errors_path = destination.with_name(f"{destination.stem}.errors.jsonl")
    errors_temporary = errors_path.with_suffix(errors_path.suffix + ".tmp")
    write_jsonl(errors_temporary, errors)
    errors_temporary.replace(errors_path)
    return MergeSummary(
        input_prompts=len(prompts),
        written=len(candidate),
        reused=reused,
        succeeded=len(successful_by_custom_id),
        existing_result_errors=existing_result_errors,
        response_errors=response_errors,
        missing_responses=len(manifest_by_custom_id) - len(response_by_custom_id),
        unwritten=unwritten,
        existing_not_in_current_prompts=len(
            existing_not_in_current_prompt_ids
        ),
        existing_not_in_current_prompt_ids=existing_not_in_current_prompt_ids,
    )


def _existing_result_error(
    record: Mapping[str, object],
    condition: str,
    task: str,
    record_index: int,
    exc: Exception,
) -> dict[str, object]:
    metadata = record.get("metadata")
    dataset_metadata: Mapping[str, object] | None = None
    if isinstance(metadata, Mapping):
        nested = metadata.get("dataset_metadata")
        if isinstance(nested, Mapping):
            dataset_metadata = nested
        elif nested is None:
            dataset_metadata = metadata
    try:
        experiment_id = canonical_experiment_id(record, condition)
    except (TypeError, ValueError):
        experiment_id = None
    return {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "record_index": record_index,
        "task": task,
        "condition": condition,
        "dataset": dataset_metadata.get("dataset") if isinstance(dataset_metadata, Mapping) else None,
        "language": dataset_metadata.get("language") if isinstance(dataset_metadata, Mapping) else None,
        "operation": "validate_existing_result",
        "error_category": "invalid_existing_result",
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _decode_response(
    response_row: Mapping[str, object],
    manifest: Mapping[str, object],
    prompt_record: Mapping[str, object],
) -> dict[str, object]:
    if "error" not in response_row:
        raise ValueError("Batch response envelope is missing the error field")
    if response_row["error"] is not None:
        raise ValueError(
            "Batch API returned an error: "
            + json.dumps(response_row["error"], ensure_ascii=False, sort_keys=True)
        )
    response = response_row.get("response")
    if not isinstance(response, Mapping):
        raise ValueError("Batch response envelope has no response object")
    status_code = response.get("status_code")
    if type(status_code) is not int or status_code != 200:
        raise ValueError(f"Batch response status_code must be integer 200; got {status_code!r}")
    body = response.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("Batch response body must be an object")
    if body.get("status") != "completed":
        raise ValueError(f"Batch response status must be 'completed'; got {body.get('status')!r}")
    if body.get("model") != manifest["model"]:
        raise ValueError("Batch response model does not match the prepared manifest")
    response_id = body.get("id")
    if not isinstance(response_id, str) or not response_id:
        raise ValueError("Batch response id must be a non-empty string")
    usage = body.get("usage")
    if not isinstance(usage, Mapping):
        raise ValueError("Batch response usage must be an object")
    token_usage: dict[str, int] = {}
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Batch response {name} must be a non-negative integer")
        token_usage[name] = value
    try:
        text = response_text(body).strip()
        prompt = Prompt.from_dict({"messages": manifest["prompt"]})
    except (TypeError, ValueError) as exc:
        raise ValueError("Batch response output or prompt is invalid") from exc
    metadata: dict[str, object] = {
        "provider": "openai",
        "response_id": response_id,
        **token_usage,
        "reasoning_effort": "none",
        "ignored_generation_config": {
            "temperature": LLM_GENERATION_CONFIG.temperature,
            "top_p": LLM_GENERATION_CONFIG.top_p,
            "top_k": LLM_GENERATION_CONFIG.top_k,
        },
    }
    request_id = response.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Batch response request_id must be a non-empty string")
    metadata["request_id"] = request_id
    result = InferenceResult(
        text=text,
        model_name=str(manifest["model"]),
        model_path=MODEL_PATH,
        prompt=prompt,
        generation_config=LLM_GENERATION_CONFIG,
        metadata=metadata,
    )
    row = legacy_result_payload(result, prompt_record)
    if not valid_result(row, str(manifest["task"])):
        raise ValueError("model output does not satisfy the declared task result contract")
    return row


def _batch_error(
    custom_id: str,
    manifest: Mapping[str, object],
    prompt: Mapping[str, object],
    operation: str,
    category: str,
    exc: Exception,
) -> dict[str, object]:
    metadata = prompt.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("prompt metadata must be an object")
    return {
        "schema_version": "1.0",
        "custom_id": custom_id,
        "experiment_id": manifest["experiment_id"],
        "task": manifest["task"],
        "condition": manifest["condition"],
        "dataset": metadata["dataset"],
        "language": metadata["language"],
        "operation": operation,
        "error_category": category,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _path_ends_with(destination: Path, expected: str) -> bool:
    expected_parts = PurePosixPath(expected).parts
    return tuple(destination.parts[-len(expected_parts) :]) == expected_parts


def _prompt_with_experiment_id(prompt: Mapping[str, object]) -> dict[str, object]:
    normalized = dict(prompt)
    metadata = prompt.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("prompt metadata must be an object")
    normalized_metadata = dict(metadata)
    pair_id = normalized_metadata.get("pair_id")
    experiment_id = normalized_metadata.get("id")
    if experiment_id is None and isinstance(pair_id, str) and pair_id:
        normalized_metadata["id"] = pair_id
        experiment_id = pair_id
    elif not isinstance(experiment_id, str) or not experiment_id:
        raise ValueError("prompt metadata id must be a non-empty string")
    if pair_id is not None and experiment_id != pair_id:
        raise ValueError("prompt metadata id and pair_id must match")
    normalized["metadata"] = normalized_metadata
    return normalized


def _fixed_generation_config(prompt: Mapping[str, object]) -> GenerationConfig:
    value = prompt.get("generation_config")
    if value is None:
        return LLM_GENERATION_CONFIG
    if not isinstance(value, Mapping):
        raise ValueError("prompt generation_config must be an object")
    try:
        requested = GenerationConfig.from_dict(dict(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("prompt generation_config is invalid") from exc
    if requested != LLM_GENERATION_CONFIG:
        raise ValueError(
            "GPT Batch uses the fixed experiment generation_config; "
            f"requested {requested.to_dict()}, expected {LLM_GENERATION_CONFIG.to_dict()}"
        )
    return requested


def _manifest_record(
    prompt: Mapping[str, object], condition: str, model: str
) -> dict[str, object]:
    destination = _destination(prompt, condition)
    return {
        "custom_id": str(prompt["id"]),
        "model": model,
        "experiment_id": canonical_experiment_id(prompt, condition),
        "task": _task(prompt),
        "condition": condition,
        "prompt": prompt["input"],
        "destination": destination,
        "destination_binding": {
            "adapter": ADAPTER_ID,
            "path": destination,
        },
    }


def _destination(prompt: Mapping[str, object], condition: str) -> str:
    metadata = prompt.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("prompt metadata must be an object")
    dataset = _path_component(metadata.get("dataset"), "dataset")
    language = _path_component(metadata.get("language"), "language")
    condition_part = _path_component(condition, "condition")
    prompt_variant = _path_component(prompt.get("prompt_variant"), "prompt_variant")
    task = _task(prompt)
    if condition_part in ADDITIONAL_CONDITIONS:
        if task != "clone_detection":
            raise ValueError("additional conditions require clone_detection task")
        return str(
            PurePosixPath(
                condition_part,
                dataset,
                language,
                f"{prompt_variant}.jsonl",
            )
        )
    if task == "method_naming":
        return str(
            PurePosixPath(
                dataset, language, "method_naming", f"{prompt_variant}.jsonl"
            )
        )
    return str(
        PurePosixPath(dataset, language, condition_part, f"{prompt_variant}.jsonl")
    )


def _task(prompt: Mapping[str, object]) -> str:
    task = prompt.get("task")
    if task not in {"clone_detection", "method_naming"}:
        raise ValueError(f"unsupported task: {task}")
    return str(task)


def _path_component(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or "/" in value:
        raise ValueError(f"prompt {name} must be one path component")
    return value


def _prompt_custom_ids(
    prompts: Iterable[Mapping[str, object]],
) -> tuple[str, ...]:
    values: list[str] = []
    for prompt in prompts:
        value = prompt.get("id")
        if not isinstance(value, str) or not value:
            raise ValueError("prompt id used as custom_id must be a non-empty string")
        values.append(value)
    _validate_unique_custom_ids(values)
    return tuple(values)


def _validate_unique_experiment_ids(
    prompts: Iterable[Mapping[str, object]],
    condition: str,
) -> None:
    seen: set[str] = set()
    for prompt in prompts:
        experiment_id = canonical_experiment_id(prompt, condition)
        if experiment_id in seen:
            raise ValueError(f"duplicate canonical experiment id: {experiment_id}")
        seen.add(experiment_id)


def _custom_ids(records: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    values: list[str] = []
    for record in records:
        value = record.get("custom_id")
        if not isinstance(value, str) or not value:
            raise ValueError("custom_id must be a non-empty string")
        values.append(value)
    _validate_unique_custom_ids(values)
    return tuple(values)


def _validate_unique_custom_ids(custom_ids: Iterable[str]) -> None:
    seen: set[str] = set()
    for custom_id in custom_ids:
        if custom_id in seen:
            raise ValueError(f"duplicate custom_id: {custom_id}")
        seen.add(custom_id)
