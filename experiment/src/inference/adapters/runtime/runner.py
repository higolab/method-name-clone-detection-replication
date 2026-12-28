from __future__ import annotations

import json
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from inference.adapters.runtime.inference_artifacts import InferenceArtifacts
from inference.adapters.runtime.inference_contract import (
    inference_request,
    normalize_prompt_record,
    validate_inference_result,
)
from inference.adapters.runtime.inference_errors import InferenceErrorFactory
from inference.adapters.runtime.model_runtime import StatusFunc
from inference.adapters.runtime.results import (
    legacy_result_payload,
    validate_task,
    valid_result,
)
from inference.adapters.runtime.resume import (
    LocalResumeSummary,
    compose_resume_results,
    prepare_resume,
    resume_summary,
)
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt


InferFunc = Callable[[Prompt, GenerationConfig], InferenceResult]
AddArgumentsFunc = Callable[[ArgumentParser], None]
ValidateArgsFunc = Callable[[ArgumentParser, Namespace], None]
AfterSingleFunc = Callable[[Namespace], None]
AfterRecordFunc = Callable[[int, Namespace], None]


@dataclass(frozen=True)
class RecordExecution:
    result: dict[str, object] | None
    errors: tuple[dict[str, object], ...]
    duration: float | None
    timing_path: Path | None


@dataclass
class InferenceRunner:
    model_name: str
    model_path: str
    model_dir: Path
    log_dir: Path
    infer: InferFunc
    print_status: StatusFunc
    description: str
    _artifacts: InferenceArtifacts = field(init=False, repr=False)
    _errors: InferenceErrorFactory = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._errors = InferenceErrorFactory(self.model_name, self.model_path)
        self._artifacts = InferenceArtifacts(
            model_name=self.model_name,
            model_path=self.model_path,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            print_status=self.print_status,
        )

    def infer_from_payload(self, payload: dict) -> InferenceResult:
        prompt, generation_config = inference_request(payload)
        return self.infer(prompt, generation_config)

    def run_single(
        self,
        input_path: Path | None,
        output_path: Path | None,
        args: Namespace,
        after_single: AfterSingleFunc | None = None,
    ) -> int:
        self.print_status("reading single input")
        try:
            if input_path is None:
                if sys.stdin.isatty():
                    raise SystemExit(
                        "No --input specified and stdin is empty. Pass --input or pipe JSON."
                    )
                payload = json.load(sys.stdin)
            else:
                with input_path.open("r", encoding="utf-8") as stream:
                    payload = json.load(stream)
            if not isinstance(payload, dict):
                raise ValueError("single inference input must be a JSON object")
            task = validate_task(payload.get("task"))
        except (OSError, TypeError, ValueError) as exc:
            error = self._errors.record(
                None,
                exc,
                operation="parse_single_record",
                category="input_record_error",
                record_index=1,
            )
            self._artifacts.write_errors(output_path, [error])
            return 1

        execution = self._execute_record(
            payload, input_path, output_path, task, record_index=1
        )
        if after_single is not None:
            after_single(args)
        if execution.result is None:
            self._artifacts.write_errors(output_path, list(execution.errors))
            return 1
        self._artifacts.initialize_output(output_path)
        try:
            result_output_path = self._artifacts.write_payload(
                execution.result, output_path
            )
        except Exception as exc:
            error = self._errors.record(
                payload,
                exc,
                operation="write_inference_result",
                category="artifact_write_error",
                record_index=1,
                task=task,
            )
            self._artifacts.write_errors(output_path, [error])
            return 1
        self._artifacts.write_errors(output_path, [])
        assert execution.duration is not None
        self.print_status(f"finished request in {execution.duration:.3f}s")
        if result_output_path is not None:
            self.print_status(f"wrote output JSONL: {result_output_path}")
        self.print_status(f"wrote timing log: {execution.timing_path}")
        return 0

    def run_jsonl(
        self,
        input_path: Path | None,
        output_path: Path | None,
        args: Namespace,
        after_record: AfterRecordFunc | None = None,
    ) -> int:
        self.print_status("reading jsonl input")
        try:
            if input_path is None:
                if sys.stdin.isatty():
                    raise SystemExit(
                        "No --input specified and stdin is empty. "
                        "Pass --input or pipe JSONL."
                    )
                lines = list(sys.stdin)
            else:
                lines = input_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            error = self._errors.record(
                None,
                exc,
                operation="read_jsonl_input",
                category="input_read_error",
            )
            self._artifacts.write_errors(output_path, [error])
            return 1

        self._artifacts.initialize_output(output_path)
        errors: list[dict[str, object]] = []
        try:
            record_index = 0
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                record_index += 1
                self.print_status(f"processing record {record_index}")
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise ValueError("JSONL inference row must be an object")
                except Exception as exc:
                    errors.append(
                        self._errors.record(
                            None,
                            exc,
                            operation="parse_jsonl_record",
                            category="input_record_error",
                            record_index=record_index,
                        )
                    )
                    if after_record is not None:
                        after_record(record_index, args)
                    continue
                try:
                    task = validate_task(payload.get("task"))
                except ValueError as exc:
                    errors.append(
                        self._errors.record(
                            payload,
                            exc,
                            operation="validate_prompt_record",
                            category="input_record_error",
                            record_index=record_index,
                        )
                    )
                    if after_record is not None:
                        after_record(record_index, args)
                    continue

                execution = self._execute_record(
                    payload, input_path, output_path, task, record_index=record_index
                )
                errors.extend(execution.errors)
                if execution.result is not None:
                    try:
                        result_output_path = self._artifacts.write_payload(
                            execution.result, output_path
                        )
                    except Exception as exc:
                        errors.append(
                            self._errors.record(
                                payload,
                                exc,
                                operation="write_inference_result",
                                category="artifact_write_error",
                                record_index=record_index,
                                task=task,
                            )
                        )
                    else:
                        assert execution.duration is not None
                        self.print_status(
                            f"finished record {record_index} in {execution.duration:.3f}s"
                        )
                        if result_output_path is not None:
                            self.print_status(
                                f"wrote output JSONL: {result_output_path}"
                            )
                        self.print_status(f"wrote timing log: {execution.timing_path}")
                if after_record is not None:
                    after_record(record_index, args)
        finally:
            self._artifacts.write_errors(output_path, errors)
        return len(errors)

    def run_jsonl_resumable(
        self,
        input_path: Path,
        output_path: Path,
        args: Namespace,
        *,
        task: str,
        condition: str,
        after_record: AfterRecordFunc | None = None,
    ) -> LocalResumeSummary:
        plan = prepare_resume(
            input_path=input_path,
            output_path=output_path,
            task=task,
            condition=condition,
            model_name=self.model_name,
            model_path=self.model_path,
            artifacts=self._artifacts,
            error_factory=self._errors,
        )
        errors = list(plan.errors)
        if plan.prompt_input_has_errors and not plan.prompts:
            self._artifacts.atomic_write_jsonl(
                self._artifacts.error_output_path(output_path), errors
            )
            return resume_summary(input_rows=plan.input_rows, errors=errors)

        generated: dict[str, dict[str, object]] = {}
        for pending_index, pending in enumerate(plan.pending, start=1):
            self.print_status(
                f"processing pending record {pending_index}/{len(plan.pending)} "
                f"(input row {pending.input_record_index})"
            )
            execution = self._execute_record(
                pending.payload,
                input_path,
                output_path,
                task,
                condition,
                pending.input_record_index,
            )
            errors.extend(execution.errors)
            if execution.result is not None:
                generated[pending.experiment_id] = execution.result
                assert execution.duration is not None
                self.print_status(
                    f"finished pending record {pending_index} "
                    f"(input row {pending.input_record_index}) in "
                    f"{execution.duration:.3f}s"
                )
                self.print_status(f"wrote timing log: {execution.timing_path}")
            if after_record is not None:
                after_record(pending.input_record_index, args)

        candidate = compose_resume_results(plan, generated, condition)
        result_path = (
            self._artifacts.partial_output_path(output_path)
            if plan.prompt_input_has_errors
            else output_path
        )
        self._artifacts.atomic_write_jsonl(result_path, candidate)
        if plan.prompt_input_has_errors:
            self.print_status(
                "prompt input is incomplete; preserved canonical output and wrote "
                f"validated results to {result_path}"
            )
        self._artifacts.atomic_write_jsonl(
            self._artifacts.error_output_path(output_path), errors
        )
        summary = resume_summary(
            input_rows=plan.input_rows,
            errors=errors,
            reused=len(plan.reusable),
            prompt_mismatches=plan.prompt_mismatches,
            inferred=len(generated),
            written=len(candidate),
            existing_not_in_current_prompt_ids=(
                plan.existing_not_in_current_prompt_ids
            ),
        )
        self.print_status(
            "resume summary: "
            f"input_rows={summary.input_rows} input_errors={summary.input_errors} "
            f"existing_result_errors={summary.existing_result_errors} "
            f"inference_errors={summary.inference_errors} "
            f"invalid_model_outputs={summary.invalid_model_outputs} "
            f"result_validation_errors={summary.result_validation_errors} "
            f"artifact_errors={summary.artifact_errors} reused={summary.reused} "
            f"unclassified_errors={summary.unclassified_errors} "
            f"mismatches={summary.prompt_mismatches} inferred={summary.inferred} "
            f"unwritten={summary.unwritten} written={summary.written}"
            " existing_not_in_current_prompts="
            f"{summary.existing_not_in_current_prompts} "
            "existing_not_in_current_prompt_ids="
            f"{summary.existing_not_in_current_prompt_ids}"
        )
        return summary

    def _execute_record(
        self,
        payload: dict[str, object],
        input_path: Path | None,
        output_path: Path | None,
        task: str,
        condition: str | None = None,
        record_index: int | None = None,
    ) -> RecordExecution:
        try:
            payload = normalize_prompt_record(payload)
        except Exception as exc:
            error = self._errors.record(
                payload,
                exc,
                operation="validate_prompt_record",
                category="input_record_error",
                record_index=record_index,
                task=task,
                condition=condition,
            )
            return RecordExecution(None, (error,), None, None)

        start = perf_counter()
        try:
            result = self.infer_from_payload(payload)
        except Exception as exc:
            duration = perf_counter() - start
            error = self._errors.inference(
                payload, exc, task, condition, record_index
            )
            error["duration_seconds"] = duration
            return RecordExecution(None, (error,), duration, None)

        duration = perf_counter() - start
        try:
            validate_inference_result(
                result, payload, self.model_name, self.model_path
            )
            result_payload = legacy_result_payload(result, payload)
        except Exception as exc:
            error = self._errors.record(
                payload,
                exc,
                operation="validate_inference_result",
                category="result_validation_error",
                record_index=record_index,
                task=task,
                condition=condition,
            )
            return RecordExecution(None, (error,), duration, None)

        try:
            invalid = not valid_result(result_payload, task)
        except Exception as exc:
            error = self._errors.record(
                payload,
                exc,
                operation="validate_inference_result",
                category="result_validation_error",
                record_index=record_index,
                task=task,
                condition=condition,
            )
            return RecordExecution(None, (error,), duration, None)
        errors = (
            [
                self._errors.invalid_result(
                    payload, task, result.text, condition, record_index
                )
            ]
            if invalid
            else []
        )
        try:
            timing_path = self._artifacts.save_timing_log(
                input_path,
                output_path,
                result,
                duration,
                payload,
                record_index if record_index is not None else 1,
            )
        except Exception as exc:
            errors.append(
                self._errors.record(
                    payload,
                    exc,
                    operation="write_timing_log",
                    category="artifact_write_error",
                    record_index=record_index,
                    task=task,
                    condition=condition,
                )
            )
            return RecordExecution(None, tuple(errors), duration, None)
        return RecordExecution(
            None if invalid else result_payload,
            tuple(errors),
            duration,
            timing_path,
        )

    def parse_args(
        self,
        add_arguments: AddArgumentsFunc | None = None,
        validate_args: ValidateArgsFunc | None = None,
    ) -> Namespace:
        parser = ArgumentParser(description=self.description)
        parser.add_argument("--input", type=Path, help="Path to an input JSON file.")
        parser.add_argument(
            "--jsonl", action="store_true", help="Read one request JSON per line."
        )
        parser.add_argument("--output", type=Path, help="Write InferenceResult JSONL.")
        parser.add_argument(
            "--output-root",
            type=Path,
            help="Directory for --output files. Default: log.",
        )
        parser.add_argument(
            "--resume-task",
            choices=("clone_detection", "method_naming"),
            help="Reuse valid same-ID, exact-prompt rows for this task.",
        )
        parser.add_argument(
            "--condition",
            help="Condition partition used with --resume-task.",
        )
        if add_arguments is not None:
            add_arguments(parser)
        args = parser.parse_args()
        if validate_args is not None:
            validate_args(parser, args)
        try:
            output_root = self._artifacts.resolve_output_root(args.output_root)
            args.output_path = self._artifacts.resolve_output_path(
                args.output, output_root
            )
        except ValueError as exc:
            parser.error(str(exc))
        if bool(args.resume_task) != bool(args.condition):
            parser.error("--resume-task and --condition must be specified together")
        if args.resume_task and (
            not args.jsonl or args.input is None or args.output_path is None
        ):
            parser.error("resumable inference requires --jsonl, --input, and --output")
        return args

    def main(
        self,
        add_arguments: AddArgumentsFunc | None = None,
        validate_args: ValidateArgsFunc | None = None,
        after_single: AfterSingleFunc | None = None,
        after_record: AfterRecordFunc | None = None,
    ) -> int:
        args = self.parse_args(add_arguments, validate_args)
        if args.resume_task:
            summary = self.run_jsonl_resumable(
                args.input,
                args.output_path,
                args,
                task=args.resume_task,
                condition=args.condition,
                after_record=after_record,
            )
            return 1 if (
                summary.input_errors
                or summary.existing_result_errors
                or summary.inference_errors
                or summary.invalid_model_outputs
                or summary.result_validation_errors
                or summary.artifact_errors
                or summary.unclassified_errors
            ) else 0
        if args.jsonl:
            error_count = self.run_jsonl(
                args.input, args.output_path, args, after_record
            )
            return 1 if error_count else 0
        return self.run_single(args.input, args.output_path, args, after_single)
