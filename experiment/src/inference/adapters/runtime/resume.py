from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from inference.adapters.runtime.inference_artifacts import InferenceArtifacts
from inference.adapters.runtime.inference_contract import normalize_prompt_record
from inference.adapters.runtime.inference_errors import InferenceErrorFactory
from inference.adapters.runtime.results import (
    canonical_experiment_id,
    canonical_reused_result,
    prompt_messages,
    validate_existing_success_result,
    validate_task,
)


@dataclass(frozen=True)
class LocalResumeSummary:
    input_rows: int
    input_errors: int
    existing_result_errors: int
    inference_errors: int
    invalid_model_outputs: int
    result_validation_errors: int
    artifact_errors: int
    unclassified_errors: int
    reused: int
    prompt_mismatches: int
    inferred: int
    unwritten: int
    written: int
    existing_not_in_current_prompts: int
    existing_not_in_current_prompt_ids: tuple[str, ...]


@dataclass(frozen=True)
class PendingResumeRecord:
    experiment_id: str
    input_record_index: int
    payload: dict[str, object]


@dataclass(frozen=True)
class ResumePlan:
    input_rows: int
    prompts: tuple[dict[str, object], ...]
    pending: tuple[PendingResumeRecord, ...]
    reusable: Mapping[str, dict[str, object]]
    errors: tuple[dict[str, object], ...]
    prompt_mismatches: int
    prompt_input_has_errors: bool
    existing_not_in_current_prompt_ids: tuple[str, ...]


def prepare_resume(
    *,
    input_path: Path,
    output_path: Path,
    task: str,
    condition: str,
    model_name: str,
    model_path: str,
    artifacts: InferenceArtifacts,
    error_factory: InferenceErrorFactory,
) -> ResumePlan:
    errors: list[dict[str, object]] = []
    try:
        prompt_rows, prompt_read_errors = artifacts.read_jsonl_rows(input_path)
    except (OSError, UnicodeError) as exc:
        error = error_factory.record(
            None,
            exc,
            operation="read_jsonl_input",
            category="input_read_error",
            task=task,
            condition=condition,
        )
        return ResumePlan(
            input_rows=0,
            prompts=(),
            pending=(),
            reusable={},
            errors=(error,),
            prompt_mismatches=0,
            prompt_input_has_errors=True,
            existing_not_in_current_prompt_ids=(),
        )
    input_rows = len(prompt_rows) + len(prompt_read_errors)
    for record_index, exc in prompt_read_errors:
        errors.append(
            error_factory.record(
                None,
                exc,
                operation="parse_prompt_record",
                category="input_record_error",
                record_index=record_index,
                task=task,
                condition=condition,
            )
        )

    selected_prompts: list[PendingResumeRecord] = []
    prompt_ids: set[str] = set()
    for record_index, record in prompt_rows:
        try:
            prompt = normalize_prompt_record(record)
            validate_task(task)
            if prompt.get("task") != task:
                raise ValueError(
                    f"prompt task {prompt.get('task')!r} does not match "
                    f"requested task {task!r}"
                )
            metadata = prompt.get("metadata")
            if not isinstance(metadata, dict) or metadata.get("condition") != condition:
                prompt_condition = (
                    metadata.get("condition") if isinstance(metadata, dict) else None
                )
                raise ValueError(
                    f"prompt condition {prompt_condition!r} does not match "
                    f"requested condition {condition!r}"
                )
            item_id = canonical_experiment_id(prompt, condition)
            if item_id in prompt_ids:
                raise ValueError(f"duplicate current prompt: {item_id}")
            prompt_ids.add(item_id)
            selected_prompts.append(
                PendingResumeRecord(item_id, record_index, prompt)
            )
        except Exception as exc:
            errors.append(
                error_factory.record(
                    record,
                    exc,
                    operation="validate_prompt_record",
                    category="input_record_error",
                    record_index=record_index,
                    task=task,
                    condition=condition,
                )
            )

    prompts = tuple(item.payload for item in selected_prompts)
    if errors and not prompts:
        return ResumePlan(
            input_rows=input_rows,
            prompts=(),
            pending=(),
            reusable={},
            errors=tuple(errors),
            prompt_mismatches=0,
            prompt_input_has_errors=True,
            existing_not_in_current_prompt_ids=(),
        )
    prompt_input_has_errors = bool(errors)

    existing_rows, existing_read_errors = (
        artifacts.read_jsonl_rows(output_path) if output_path.is_file() else ([], [])
    )
    for record_index, exc in existing_read_errors:
        errors.append(
            error_factory.record(
                None,
                exc,
                operation="parse_existing_result",
                category="invalid_existing_result",
                record_index=record_index,
                task=task,
                condition=condition,
            )
        )

    existing_by_id: dict[str, tuple[int, dict[str, object]]] = {}
    invalid_existing_ids: set[str] = set()
    for record_index, record in existing_rows:
        item_id: str | None = None
        try:
            item_id = canonical_experiment_id(record, condition)
            validate_existing_success_result(
                record,
                condition,
                task,
                model_name,
                model_path,
            )
            if item_id in existing_by_id or item_id in invalid_existing_ids:
                existing_by_id.pop(item_id, None)
                invalid_existing_ids.add(item_id)
                raise ValueError(f"duplicate existing result: {item_id}")
            existing_by_id[item_id] = (record_index, record)
        except Exception as exc:
            if item_id is not None:
                existing_by_id.pop(item_id, None)
                invalid_existing_ids.add(item_id)
            errors.append(
                error_factory.record(
                    record,
                    exc,
                    operation="validate_existing_result",
                    category="invalid_existing_result",
                    record_index=record_index,
                    task=task,
                    condition=condition,
                )
            )

    reusable: dict[str, dict[str, object]] = {}
    prompt_mismatches = 0
    for prompt in prompts:
        item_id = canonical_experiment_id(prompt, condition)
        existing_item = existing_by_id.get(item_id)
        if existing_item is None:
            continue
        record_index, record = existing_item
        try:
            if prompt_messages(record) != prompt["input"]:
                prompt_mismatches += 1
                continue
            reusable[item_id] = canonical_reused_result(
                record,
                prompt,
                condition,
                task,
                model_name,
                model_path,
            )
        except Exception as exc:
            errors.append(
                error_factory.record(
                    record,
                    exc,
                    operation="validate_existing_result",
                    category="invalid_existing_result",
                    record_index=record_index,
                    task=task,
                    condition=condition,
                )
            )

    pending = tuple(
        item
        for item in selected_prompts
        if item.experiment_id not in reusable
    )
    existing_not_in_current_prompt_ids = tuple(
        sorted(set(existing_by_id) - prompt_ids)
    )
    return ResumePlan(
        input_rows=input_rows,
        prompts=prompts,
        pending=pending,
        reusable=reusable,
        errors=tuple(errors),
        prompt_mismatches=prompt_mismatches,
        prompt_input_has_errors=prompt_input_has_errors,
        existing_not_in_current_prompt_ids=existing_not_in_current_prompt_ids,
    )


def compose_resume_results(
    plan: ResumePlan,
    generated: Mapping[str, dict[str, object]],
    condition: str,
) -> list[dict[str, object]]:
    candidate: list[dict[str, object]] = []
    for prompt in plan.prompts:
        item_id = canonical_experiment_id(prompt, condition)
        row = generated[item_id] if item_id in generated else plan.reusable.get(item_id)
        if row is not None:
            candidate.append(row)
    return candidate


def resume_summary(
    *,
    input_rows: int,
    errors: Sequence[Mapping[str, object]],
    reused: int = 0,
    prompt_mismatches: int = 0,
    inferred: int = 0,
    written: int = 0,
    existing_not_in_current_prompt_ids: tuple[str, ...] = (),
) -> LocalResumeSummary:
    categories = Counter(str(error.get("error_category")) for error in errors)
    classified = {
        "input_read_error",
        "input_record_error",
        "invalid_existing_result",
        "inference_error",
        "invalid_model_output",
        "result_validation_error",
        "artifact_write_error",
    }
    return LocalResumeSummary(
        input_rows=input_rows,
        input_errors=(
            categories["input_read_error"] + categories["input_record_error"]
        ),
        existing_result_errors=categories["invalid_existing_result"],
        inference_errors=categories["inference_error"],
        invalid_model_outputs=categories["invalid_model_output"],
        result_validation_errors=categories["result_validation_error"],
        artifact_errors=categories["artifact_write_error"],
        unclassified_errors=sum(
            count for category, count in categories.items() if category not in classified
        ),
        reused=reused,
        prompt_mismatches=prompt_mismatches,
        inferred=inferred,
        unwritten=input_rows - written,
        written=written,
        existing_not_in_current_prompts=len(existing_not_in_current_prompt_ids),
        existing_not_in_current_prompt_ids=existing_not_in_current_prompt_ids,
    )
