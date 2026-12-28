from __future__ import annotations

from collections.abc import Mapping

from inference.adapters.runtime.config import LLM_GENERATION_CONFIG
from inference.adapters.runtime.results import canonical_experiment_id
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt


def inference_request(
    payload: Mapping[str, object],
) -> tuple[Prompt, GenerationConfig]:
    generation_config = payload.get("generation_config")
    serialized_prompt = payload.get("prompt")
    current_input = payload.get("input")
    if serialized_prompt is not None:
        if not isinstance(serialized_prompt, dict):
            raise ValueError("serialized prompt must be an object")
        prompt = Prompt.from_dict(serialized_prompt)
        if current_input is not None and prompt.to_messages() != current_input:
            raise ValueError("prompt and input fields do not contain the same messages")
    elif current_input is not None:
        prompt = Prompt.from_dict({"messages": current_input})
    else:
        raise ValueError("inference payload has neither input nor prompt messages")
    return (
        prompt,
        GenerationConfig.from_dict(generation_config)
        if generation_config is not None
        else LLM_GENERATION_CONFIG,
    )


def normalize_prompt_record(payload: Mapping[str, object]) -> dict[str, object]:
    normalized = dict(payload)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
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
    for name in ("dataset", "language", "condition"):
        value = normalized_metadata.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"prompt metadata {name} must be a non-empty string")
    normalized["metadata"] = normalized_metadata
    canonical_experiment_id(normalized, normalized_metadata["condition"])
    return normalized


def validate_inference_result(
    result: InferenceResult,
    payload: Mapping[str, object],
    model_name: str,
    model_path: str,
) -> None:
    expected_prompt, expected_config = inference_request(payload)
    if result.model_name != model_name:
        raise ValueError("inference result model_name does not match the runner")
    if result.model_path != model_path:
        raise ValueError("inference result model_path does not match the runner")
    if result.prompt != expected_prompt:
        raise ValueError("inference result prompt does not match the request")
    if result.generation_config != expected_config:
        raise ValueError(
            "inference result generation_config does not match the request"
        )
