from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from inference.adapters.runtime.results import (
    canonical_experiment_id,
    index_existing_results,
    legacy_result_payload,
    valid_result,
    validate_existing_success_result,
)
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from lib.data import read_jsonl, write_jsonl


PATCH_OPERATION = "import_user_supplied_completed_response"
PATCH_KEYS = frozenset({
    "schema_version",
    "experiment_id",
    "custom_id",
    "text",
    "model_name",
    "model_path",
    "generation_config",
    "provenance",
})


@dataclass(frozen=True)
class PatchSummary:
    input_prompts: int
    existing_results: int
    patched: int
    written: int
    remaining_errors: int


def apply_completed_response_patches(
    prompts_path: Path,
    results_path: Path,
    errors_path: Path,
    patches_path: Path,
) -> PatchSummary:
    prompts = tuple(read_jsonl(prompts_path))
    existing = tuple(read_jsonl(results_path))
    errors = tuple(read_jsonl(errors_path))
    patches = tuple(read_jsonl(patches_path))
    if not prompts:
        raise ValueError("prompts must not be empty")
    if not patches:
        raise ValueError("completed response patches must not be empty")

    condition, task = _prompt_scope(prompts)
    prompt_order: list[str] = []
    prompts_by_id: dict[str, dict[str, object]] = {}
    prompts_by_custom_id: dict[str, dict[str, object]] = {}
    for prompt_record in prompts:
        experiment_id = canonical_experiment_id(prompt_record, condition)
        custom_id = prompt_record.get("id")
        if not isinstance(custom_id, str) or not custom_id:
            raise ValueError("prompt custom id must be a non-empty string")
        if experiment_id in prompts_by_id:
            raise ValueError(f"duplicate prompt experiment id: {experiment_id}")
        if custom_id in prompts_by_custom_id:
            raise ValueError(f"duplicate prompt custom id: {custom_id}")
        prompt_order.append(experiment_id)
        prompts_by_id[experiment_id] = prompt_record
        prompts_by_custom_id[custom_id] = prompt_record

    patch_models = {_required_string(item, "model_name") for item in patches}
    patch_paths = {_required_string(item, "model_path") for item in patches}
    if len(patch_models) != 1 or len(patch_paths) != 1:
        raise ValueError("all completed response patches must use one model identity")
    model_name = next(iter(patch_models))
    model_path = next(iter(patch_paths))

    existing_by_id = index_existing_results(existing, condition)
    unknown_existing = sorted(set(existing_by_id) - set(prompts_by_id))
    if unknown_existing:
        raise ValueError(f"existing results are absent from prompts: {unknown_existing!r}")
    for record in existing:
        validate_existing_success_result(
            record, condition, task, model_name, model_path
        )

    errors_by_id: dict[str, dict[str, object]] = {}
    for error in errors:
        experiment_id = _required_string(error, "experiment_id")
        if experiment_id in errors_by_id:
            raise ValueError(f"duplicate error experiment id: {experiment_id}")
        errors_by_id[experiment_id] = error

    patched_by_id: dict[str, dict[str, object]] = {}
    for patch in patches:
        row = _patched_result(
            patch,
            prompts_by_id,
            prompts_by_custom_id,
            errors_by_id,
            existing_by_id,
            condition,
            task,
        )
        experiment_id = _required_string(patch, "experiment_id")
        if experiment_id in patched_by_id:
            raise ValueError(f"duplicate completed response patch: {experiment_id}")
        patched_by_id[experiment_id] = row

    combined = {**existing_by_id, **patched_by_id}
    missing = sorted(set(prompts_by_id) - set(combined))
    if missing:
        raise ValueError(f"patched results remain incomplete: {missing!r}")
    ordered_results = tuple(combined[experiment_id] for experiment_id in prompt_order)
    remaining_errors = tuple(
        error
        for experiment_id, error in errors_by_id.items()
        if experiment_id not in patched_by_id
    )
    _atomic_write_pair(
        results_path, ordered_results, errors_path, remaining_errors
    )
    return PatchSummary(
        input_prompts=len(prompts),
        existing_results=len(existing),
        patched=len(patched_by_id),
        written=len(ordered_results),
        remaining_errors=len(remaining_errors),
    )


def _patched_result(
    patch: Mapping[str, object],
    prompts_by_id: Mapping[str, dict[str, object]],
    prompts_by_custom_id: Mapping[str, dict[str, object]],
    errors_by_id: Mapping[str, dict[str, object]],
    existing_by_id: Mapping[str, dict[str, object]],
    condition: str,
    task: str,
) -> dict[str, object]:
    if set(patch) != PATCH_KEYS:
        raise ValueError(
            f"completed response patch fields must be exactly {sorted(PATCH_KEYS)!r}"
        )
    if patch.get("schema_version") != "1.0":
        raise ValueError("completed response patch schema_version must be '1.0'")
    experiment_id = _required_string(patch, "experiment_id")
    custom_id = _required_string(patch, "custom_id")
    if experiment_id not in errors_by_id:
        raise ValueError(f"completed response patch {experiment_id} has no matching error")
    if experiment_id in existing_by_id:
        raise ValueError(f"completed response patch {experiment_id} already has a result")
    prompt_record = prompts_by_id.get(experiment_id)
    if prompt_record is None:
        raise ValueError(f"completed response patch has unknown experiment id: {experiment_id}")
    if prompts_by_custom_id.get(custom_id) is not prompt_record:
        raise ValueError(
            f"completed response patch {experiment_id} has mismatched custom id"
        )
    error_custom_id = errors_by_id[experiment_id].get("custom_id")
    if error_custom_id != custom_id:
        raise ValueError(
            f"completed response patch {experiment_id} does not match error custom id"
        )

    config_value = patch.get("generation_config")
    if not isinstance(config_value, dict):
        raise ValueError("completed response patch generation_config must be an object")
    config = GenerationConfig.from_dict(config_value)
    _validate_generation_config(config)
    provenance = patch.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("completed response patch provenance must be an object")
    if provenance.get("operation") != PATCH_OPERATION:
        raise ValueError(f"completed response patch operation must be {PATCH_OPERATION!r}")
    if provenance.get("response_envelope_available") is not False:
        raise ValueError("response_envelope_available must explicitly be false")

    prompt_messages = prompt_record.get("input")
    if not isinstance(prompt_messages, list):
        raise ValueError(f"prompt {experiment_id} input must be a list")
    result = InferenceResult(
        text=_required_string(patch, "text"),
        model_name=_required_string(patch, "model_name"),
        model_path=_required_string(patch, "model_path"),
        prompt=Prompt.from_dict({"messages": prompt_messages}),
        generation_config=config,
        metadata={
            "provider": "openai",
            "reasoning_effort": "none",
            "ignored_generation_config": {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
            },
            "patch_provenance": dict(provenance),
        },
    )
    row = legacy_result_payload(result, prompt_record)
    if not valid_result(row, task):
        raise ValueError(f"completed response patch {experiment_id} has invalid text")
    if canonical_experiment_id(row, condition) != experiment_id:
        raise ValueError(f"completed response patch {experiment_id} changed identity")
    return row


def _prompt_scope(prompts: Sequence[Mapping[str, object]]) -> tuple[str, str]:
    conditions: set[str] = set()
    tasks: set[str] = set()
    for prompt in prompts:
        metadata = prompt.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError("prompt metadata must be an object")
        conditions.add(_required_string(metadata, "condition"))
        tasks.add(_required_string(prompt, "task"))
    if len(conditions) != 1 or len(tasks) != 1:
        raise ValueError("all prompts must use one condition and task")
    return next(iter(conditions)), next(iter(tasks))


def _required_string(record: Mapping[str, object], name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_generation_config(config: GenerationConfig) -> None:
    if type(config.max_new_tokens) is not int or config.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(config.top_k) is not int or config.top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if type(config.temperature) not in (int, float):
        raise ValueError("temperature must be a number")
    if type(config.top_p) not in (int, float):
        raise ValueError("top_p must be a number")


def _atomic_write_pair(
    results_path: Path,
    results: Sequence[Mapping[str, object]],
    errors_path: Path,
    errors: Sequence[Mapping[str, object]],
) -> None:
    results_temporary = results_path.with_suffix(results_path.suffix + ".tmp")
    errors_temporary = errors_path.with_suffix(errors_path.suffix + ".tmp")
    write_jsonl(results_temporary, results)
    write_jsonl(errors_temporary, errors)
    results_temporary.replace(results_path)
    errors_temporary.replace(errors_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply verified user-supplied completed Responses outputs."
    )
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--patches", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = apply_completed_response_patches(
        args.prompts, args.results, args.errors, args.patches
    )
    print(asdict(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
