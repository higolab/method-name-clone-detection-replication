from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from inference.adapters.runtime.config import LLM_GENERATION_CONFIG
from inference.adapters.runtime.method_names import valid_method_name
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult


LEGACY_RESULT_KEYS = frozenset(
    {
        "text",
        "model_name",
        "model_path",
        "prompt",
        "generation_config",
        "metadata",
    }
)
EXECUTION_TIMING_FIELDS = frozenset(
    {"load_seconds", "generation_seconds", "duration_seconds", "tp_fallback_seconds"}
)
KNOWN_CONDITIONS = frozenset(
    {
        "original", "mask", "good_name", "semantic_mismatch_name",
        "name_only", "pair_level_shuffled_good_name", "similar_but_wrong_name",
    }
)
SUPPORTED_TASKS = frozenset({"clone_detection", "method_naming"})


@dataclass(frozen=True)
class ReuseSelection:
    reused: tuple[dict[str, object], ...]
    pending: tuple[dict[str, object], ...]
    prompt_mismatches: tuple[str, ...]


def canonical_experiment_id(record: Mapping[str, object], condition: str) -> str:
    metadata = record.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("record metadata must be an object")
    nested = metadata.get("dataset_metadata")
    scopes: tuple[Mapping[str, object], ...]
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise ValueError("record dataset metadata must be an object")
        scopes = (nested, metadata)
    else:
        scopes = (metadata,)
    dataset_metadata = nested if isinstance(nested, Mapping) else metadata
    dataset, language = _identity_context(dataset_metadata)
    identities = [
        _canonical_identity(_metadata_identity(scope), dataset, language, condition)
        for scope in scopes
        if "id" in scope or "pair_id" in scope
    ]
    if not identities:
        raise ValueError("record has no experiment id")
    if len(set(identities)) != 1:
        raise ValueError("top-level and nested metadata identify different experiments")
    canonical = identities[0]
    for scope in scopes:
        relative_path = scope.get("relative_path")
        if relative_path is None:
            continue
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError("record relative_path must be a non-empty string")
        relative_id = _relative_identity(relative_path, dataset_metadata, condition)
        if relative_id != canonical:
            raise ValueError("record relative_path does not match id/pair_id")
    return canonical


def _canonical_identity(
    raw: str, dataset: str, language: str, condition: str
) -> str:
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or len(path.parts) < 3
        or path.as_posix() != raw
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("record experiment id must be a normalized relative path")
    parts = list(path.parts)
    if len(parts) >= 4 and parts[2] == condition:
        parts.pop(2)
    elif len(parts) >= 4 and parts[2] in KNOWN_CONDITIONS:
        raise ValueError("record experiment id condition does not match metadata")
    if parts[:2] != [dataset, language]:
        raise ValueError("record experiment id dataset or language does not match metadata")
    return "/".join(parts)


def _relative_identity(
    relative_path: str,
    metadata: Mapping[str, object],
    condition: str,
) -> str:
    dataset, language = _identity_context(metadata)
    path = PurePosixPath(relative_path)
    if (
        path.is_absolute()
        or not path.parts
        or path.as_posix() != relative_path
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("record relative_path must be a normalized relative path")
    prefix = f"{dataset}/{language}/"
    raw = relative_path if relative_path.startswith(prefix) else prefix + relative_path
    return _canonical_identity(raw, dataset, language, condition)


def _identity_context(metadata: Mapping[str, object]) -> tuple[str, str]:
    dataset = metadata.get("dataset")
    language = metadata.get("language")
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("record dataset must be a non-empty string")
    if not isinstance(language, str) or not language:
        raise ValueError("record language must be a non-empty string")
    return dataset, language


def _metadata_identity(metadata: Mapping[str, object]) -> str:
    current_id = metadata.get("id")
    legacy_id = metadata.get("pair_id")
    if current_id is not None:
        if not isinstance(current_id, str) or not current_id:
            raise ValueError("record experiment id must be a non-empty string")
        if legacy_id is not None and legacy_id != current_id:
            raise ValueError("record metadata id and pair_id do not match")
        raw = current_id
    elif isinstance(legacy_id, str) and legacy_id:
        raw = legacy_id
    else:
        raise ValueError("record has no experiment id")
    return raw


def validate_experiment_condition(
    record: Mapping[str, object], expected_condition: str
) -> None:
    metadata = record.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("record metadata must be an object")
    nested = metadata.get("dataset_metadata")
    dataset_metadata = nested if nested is not None else metadata
    if not isinstance(dataset_metadata, Mapping):
        raise ValueError("record dataset metadata must be an object")
    condition = dataset_metadata.get("condition")
    if not isinstance(condition, str) or not condition:
        raise ValueError("record condition must be a non-empty string")
    if condition != expected_condition:
        raise ValueError(
            f"record condition {condition!r} does not match "
            f"requested condition {expected_condition!r}"
        )
    top_level_condition = metadata.get("condition")
    if nested is not None and top_level_condition is not None:
        if top_level_condition != condition:
            raise ValueError(
                "top-level and nested dataset metadata have different conditions"
            )


def legacy_result_payload(
    result: InferenceResult, prompt_record: Mapping[str, object]
) -> dict[str, object]:
    prompt_metadata = prompt_record["metadata"]
    if not isinstance(prompt_metadata, Mapping):
        raise ValueError("prompt metadata must be an object")
    dataset_metadata = dict(prompt_metadata)
    pair_id = dataset_metadata.get("pair_id")
    experiment_id = dataset_metadata.get("id")
    if experiment_id is None and isinstance(pair_id, str) and pair_id:
        dataset_metadata["id"] = pair_id
        experiment_id = pair_id
    elif not isinstance(experiment_id, str) or not experiment_id:
        raise ValueError("prompt metadata id must be a non-empty string")
    if pair_id is not None and experiment_id != pair_id:
        raise ValueError("prompt metadata id and pair_id must identify the same experiment")
    metadata = _without_execution_timing(result.metadata)
    assert isinstance(metadata, dict)
    metadata["dataset_metadata"] = dataset_metadata
    return {
        "text": result.text,
        "model_name": result.model_name,
        "model_path": result.model_path,
        "prompt": result.prompt.to_dict(),
        "generation_config": result.generation_config.to_dict(),
        "metadata": metadata,
    }


def index_existing_results(
    records: Iterable[dict[str, object]], condition: str
) -> dict[str, dict[str, object]]:
    indexed: dict[str, dict[str, object]] = {}
    for record in records:
        validate_experiment_condition(record, condition)
        item_id = canonical_experiment_id(record, condition)
        if item_id in indexed:
            raise ValueError(f"duplicate existing result: {item_id}")
        indexed[item_id] = record
    return indexed


def validate_existing_success_result(
    record: Mapping[str, object],
    condition: str,
    task: str,
    model_name: str,
    model_path: str,
) -> tuple[str, InferenceResult]:
    validate_task(task)
    validate_experiment_condition(record, condition)
    experiment_id = canonical_experiment_id(record, condition)
    missing = sorted(LEGACY_RESULT_KEYS - set(record))
    unexpected = sorted(set(record) - LEGACY_RESULT_KEYS)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected keys: {', '.join(unexpected)}")
        raise ValueError("existing result has " + "; ".join(details))
    generation_config = record.get("generation_config")
    if not isinstance(generation_config, dict):
        raise ValueError("existing result generation_config must be an object")
    expected_config_keys = set(LLM_GENERATION_CONFIG.to_dict())
    if set(generation_config) != expected_config_keys:
        raise ValueError(
            "existing result generation_config fields must be exactly "
            f"{sorted(expected_config_keys)!r}"
        )
    for name in ("max_new_tokens", "top_k"):
        value = generation_config[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"existing result generation_config {name} must be an integer"
            )
    for name in ("temperature", "top_p"):
        value = generation_config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"existing result generation_config {name} must be a number"
            )
    try:
        parsed = InferenceResult.from_dict(dict(record))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"existing result schema is invalid: {exc}") from exc
    if not isinstance(parsed.model_name, str) or not parsed.model_name:
        raise ValueError("existing result model_name must be a non-empty string")
    if not isinstance(parsed.model_path, str) or not parsed.model_path:
        raise ValueError("existing result model_path must be a non-empty string")
    if not isinstance(parsed.metadata, dict):
        raise ValueError("existing result metadata must be an object")
    if not valid_result(record, task):
        raise ValueError(f"existing result text does not satisfy the {task} contract")
    if parsed.model_name != model_name or parsed.model_path != model_path:
        raise ValueError(
            "existing result model identity does not match the requested backend"
        )
    return experiment_id, parsed


def canonical_reused_result(
    record: Mapping[str, object],
    prompt_record: Mapping[str, object],
    condition: str,
    task: str,
    model_name: str,
    model_path: str,
) -> dict[str, object]:
    experiment_id, parsed = validate_existing_success_result(
        record,
        condition,
        task,
        model_name,
        model_path,
    )
    expected_messages = prompt_record.get("input")
    if prompt_messages(record) != expected_messages:
        raise ValueError("existing result prompt does not match the current prompt")
    requested_generation_config = prompt_record.get("generation_config")
    if requested_generation_config is not None and not isinstance(
        requested_generation_config, dict
    ):
        raise ValueError("prompt generation_config must be an object")
    expected_generation_config = (
        GenerationConfig.from_dict(requested_generation_config).to_dict()
        if requested_generation_config is not None
        else LLM_GENERATION_CONFIG.to_dict()
    )
    if parsed.generation_config.to_dict() != expected_generation_config:
        raise ValueError(
            "existing result generation_config does not match the requested configuration"
        )
    prompt_metadata = prompt_record.get("metadata")
    if not isinstance(prompt_metadata, Mapping):
        raise ValueError("prompt metadata must be an object")
    metadata = record["metadata"]
    assert isinstance(metadata, Mapping)
    dataset_metadata = metadata.get("dataset_metadata")
    if dataset_metadata is None:
        normalized_dataset_metadata = {
            key: metadata[key]
            for key in prompt_metadata
            if key in metadata
        }
        runtime_metadata = {
            key: value
            for key, value in metadata.items()
            if key not in prompt_metadata and key not in {"id", "pair_id"}
        }
    elif isinstance(dataset_metadata, Mapping):
        normalized_dataset_metadata = dict(dataset_metadata)
        runtime_metadata = {
            key: value for key, value in metadata.items() if key != "dataset_metadata"
        }
    else:
        raise ValueError("existing result dataset_metadata must be an object")
    normalized_dataset_metadata["id"] = experiment_id
    if "pair_id" in normalized_dataset_metadata or "pair_id" in prompt_metadata:
        normalized_dataset_metadata["pair_id"] = experiment_id
    comparable_saved_metadata = dict(normalized_dataset_metadata)
    comparable_prompt_metadata = dict(prompt_metadata)
    comparable_saved_metadata.pop("pair_id", None)
    comparable_prompt_metadata.pop("pair_id", None)
    if comparable_saved_metadata != comparable_prompt_metadata:
        raise ValueError(
            "existing result dataset metadata does not match the current prompt metadata"
        )
    normalized_metadata = _without_execution_timing(runtime_metadata)
    assert isinstance(normalized_metadata, dict)
    normalized_metadata["dataset_metadata"] = normalized_dataset_metadata
    normalized = dict(record)
    normalized["metadata"] = normalized_metadata
    return normalized


def _without_execution_timing(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            key: _without_execution_timing(item)
            for key, item in value.items()
            if key not in EXECUTION_TIMING_FIELDS
        }
    if isinstance(value, list):
        return [_without_execution_timing(item) for item in value]
    return value


def prompt_messages(record: Mapping[str, object]) -> list[dict[str, str]]:
    prompt = record.get("prompt")
    messages = prompt.get("messages") if isinstance(prompt, Mapping) else record.get("input")
    if not isinstance(messages, list):
        raise ValueError("record has no prompt messages")
    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError("record prompt message must be an object")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError("record prompt message has an invalid role")
        if not isinstance(message.get("content"), str):
            raise ValueError("record prompt message content must be a string")
    return messages


def valid_result(record: Mapping[str, object], task: str) -> bool:
    validate_task(task)
    text = record.get("text")
    if not isinstance(text, str):
        return False
    value = text.strip()
    if task == "clone_detection":
        return value in {"Yes", "No"}
    if task == "method_naming":
        return valid_method_name(_method_result_language(record), value)
    raise AssertionError(f"unhandled supported task: {task}")


def _method_result_language(record: Mapping[str, object]) -> str:
    metadata = record.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("method-naming result metadata must be an object")
    nested = metadata.get("dataset_metadata")
    if nested is None:
        dataset_metadata = metadata
    elif isinstance(nested, Mapping):
        dataset_metadata = nested
    else:
        raise ValueError("method-naming result dataset_metadata must be an object")
    language = dataset_metadata.get("language")
    if not isinstance(language, str) or not language:
        raise ValueError("method-naming result language must be a non-empty string")
    return language


def validate_task(task: object) -> str:
    if not isinstance(task, str) or not task:
        raise ValueError("inference prompt task must be a non-empty string")
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"unsupported task: {task}")
    return task


def select_pending_prompts(
    prompts: Iterable[dict[str, object]],
    existing: Mapping[str, dict[str, object]],
    condition: str,
    task: str,
    model_name: str,
    model_path: str,
) -> ReuseSelection:
    reused, pending, mismatches = [], [], []
    for prompt in prompts:
        item_id = canonical_experiment_id(prompt, condition)
        old = existing.get(item_id)
        if old is None:
            pending.append(prompt)
            continue
        try:
            same_prompt = prompt_messages(old) == prompt["input"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"existing result {item_id} has an invalid prompt") from exc
        if not same_prompt:
            pending.append(prompt)
            mismatches.append(item_id)
        else:
            try:
                reused.append(
                    canonical_reused_result(
                        old, prompt, condition, task, model_name, model_path
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    f"existing result {item_id} is not reusable: {exc}"
                ) from exc
    return ReuseSelection(tuple(reused), tuple(pending), tuple(mismatches))
