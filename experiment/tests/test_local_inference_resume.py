from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from inference.adapters.runtime.config import LLM_GENERATION_CONFIG
from inference.adapters.runtime.inference_contract import (
    inference_request,
    normalize_prompt_record,
    validate_inference_result,
)
from inference.adapters.runtime.inference_errors import InferenceErrorFactory
from inference.adapters.runtime.inference_artifacts import InferenceArtifacts
from inference.adapters.runtime.resume import prepare_resume, resume_summary
from inference.adapters.runtime.runner import InferenceRunner
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt


def prompt_record(item_id: str, content: str) -> dict[str, object]:
    return {
        "id": f"request-{item_id}",
        "input": [{"role": "user", "content": content}],
        "metadata": {
            "id": f"scb/java/{item_id}",
            "pair_id": f"scb/java/{item_id}",
            "dataset": "scb",
            "language": "java",
            "condition": "mask",
        },
        "prompt_variant": "type4_clone_definition_prompt",
        "task": "clone_detection",
    }


def result_record(item_id: str, content: str, text: str = "Yes") -> dict[str, object]:
    return {
        "text": text,
        "model_name": "fixture",
        "model_path": "fixture/path",
        "prompt": {"messages": [{"role": "user", "content": content}]},
        "generation_config": {
            "max_new_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
        },
        "metadata": {
            "dataset_metadata": {
                "id": f"scb/java/{item_id}",
                "pair_id": f"scb/java/{item_id}",
                "dataset": "scb",
                "language": "java",
                "condition": "mask",
            }
        },
    }


class LocalInferenceResumeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.calls: list[str] = []

        def infer(prompt: Prompt, config: GenerationConfig) -> InferenceResult:
            content = prompt.messages[-1].content
            self.calls.append(content)
            if content == "explode":
                raise RuntimeError("fixture inference failure")
            return InferenceResult(
                text=(
                    "Maybe"
                    if content == "invalid"
                    else "No" if content == "changed" else "Yes"
                ),
                model_name="fixture",
                model_path="fixture/path",
                prompt=prompt,
                generation_config=config,
                metadata={"generation_seconds": 0.1},
            )

        self.runner = InferenceRunner(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            infer=infer,
            print_status=lambda _message: None,
            description="fixture",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_inference_contract_normalizes_requests_and_rejects_result_mismatches(
        self,
    ) -> None:
        payload = prompt_record("Clone0", "same")
        prompt, config = inference_request(payload)
        normalized = normalize_prompt_record(payload)

        self.assertEqual(prompt, Prompt.from_text("same"))
        self.assertEqual(config, LLM_GENERATION_CONFIG)
        self.assertEqual(normalized["metadata"]["id"], "scb/java/Clone0")

        mismatches = {
            "model_name": {"model_name": "other-model"},
            "model_path": {"model_path": "other/path"},
            "prompt": {"prompt": Prompt.from_text("different")},
            "generation_config": {
                "generation_config": GenerationConfig(max_new_tokens=1)
            },
        }
        for field, replacement in mismatches.items():
            with self.subTest(field=field):
                values = {
                    "text": "Yes",
                    "model_name": "fixture",
                    "model_path": "fixture/path",
                    "prompt": prompt,
                    "generation_config": config,
                    "metadata": {},
                    **replacement,
                }
                result = InferenceResult(**values)
                with self.assertRaisesRegex(ValueError, field):
                    validate_inference_result(
                        result,
                        payload,
                        "fixture",
                        "fixture/path",
                    )

    def test_inference_error_factory_records_exception_details(self) -> None:
        payload = prompt_record("Clone0", "same")
        exception = ValueError("broken")
        exception.error_details = {"failed_operation": "fixture"}

        error = InferenceErrorFactory("fixture", "fixture/path").record(
            payload,
            exception,
            operation="validate_prompt_record",
            category="input_record_error",
            record_index=3,
        )

        self.assertEqual(error["error_type"], "ValueError")
        self.assertEqual(error["error"], "broken")
        self.assertEqual(error["error_details"], {"failed_operation": "fixture"})

    def test_timing_log_preserves_each_gemma_load_attempt_duration(self) -> None:
        result = InferenceResult(
            text="Yes",
            model_name="fixture",
            model_path="fixture/path",
            prompt=Prompt.from_text("question"),
            generation_config=GenerationConfig(max_new_tokens=16),
            metadata={
                "load_seconds": 4.0,
                "generation_seconds": 2.0,
                "gemma_oom_recovery": {
                    "load_attempts": [
                        {"backend": "single", "load_seconds": 1.5},
                        {"backend": "offload", "load_seconds": 2.5},
                    ],
                },
            },
        )

        artifacts = InferenceArtifacts(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            print_status=lambda _message: None,
        )
        path = artifacts.save_timing_log(
            None,
            None,
            result,
            6.0,
            prompt_record("Clone0", "question"),
            7,
        )

        timing = json.loads(path.read_text())
        self.assertEqual(timing["experiment_id"], "scb/java/Clone0")
        self.assertEqual(timing["record_index"], 7)
        self.assertEqual(timing["condition"], "mask")
        self.assertEqual(
            timing["load_attempts"],
            [
                {"backend": "single", "load_seconds": 1.5},
                {"backend": "offload", "load_seconds": 2.5},
            ],
        )

    def test_artifacts_preserve_output_error_partial_and_timing_contracts(self) -> None:
        artifacts = InferenceArtifacts(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            print_status=lambda _message: None,
        )
        output_path = self.root / "a.jsonl"
        malformed_path = self.root / "malformed.jsonl"
        malformed_path.write_text(
            "not-json\n[]\n" + json.dumps({"id": "valid"}) + "\n",
            encoding="utf-8",
        )

        self.assertEqual(
            artifacts.normalize_output_path(Path("./results/a.jsonl")),
            Path("results/a.jsonl"),
        )
        self.assertEqual(
            artifacts.normalize_output_path(Path("../elsewhere/a.jsonl")),
            Path("a.jsonl"),
        )
        self.assertEqual(
            artifacts.error_output_path(output_path),
            self.root / "a.errors.jsonl",
        )
        self.assertEqual(
            artifacts.partial_output_path(output_path),
            self.root / "a.partial.jsonl",
        )

        records, read_errors = artifacts.read_jsonl_rows(malformed_path)
        self.assertEqual(records, [(3, {"id": "valid"})])
        self.assertEqual(
            [(index, str(error)) for index, error in read_errors],
            [(1, "Expecting value: line 1 column 1 (char 0)"), (2, "JSONL row must be an object")],
        )

        artifacts.initialize_output(output_path)
        artifacts.write_payload({"id": "first"}, output_path)
        artifacts.write_payload({"id": "second"}, output_path)
        self.assertEqual(
            self._read_jsonl(output_path),
            [{"id": "first"}, {"id": "second"}],
        )

        artifacts.atomic_write_jsonl(output_path, [{"id": "replacement"}])
        self.assertEqual(self._read_jsonl(output_path), [{"id": "replacement"}])
        self.assertEqual(
            list(self.root.glob(".a.jsonl.*.tmp")),
            [],
        )

        error_path = artifacts.write_errors(output_path, [])
        self.assertEqual(error_path, self.root / "a.errors.jsonl")
        self.assertEqual(error_path.read_text(encoding="utf-8"), "")

        result = InferenceResult(
            text="Yes",
            model_name="fixture",
            model_path="fixture/path",
            prompt=Prompt.from_text("question"),
            generation_config=GenerationConfig(max_new_tokens=16),
            metadata={
                "load_seconds": 4.0,
                "generation_seconds": 2.0,
                "tp_fallback_seconds": 1.0,
                "input_tokens": 3,
                "output_tokens": 4,
                "total_tokens": 7,
                "gemma_oom_recovery": {"load_attempts": [{"backend": "single"}]},
            },
        )
        timing_path = artifacts.save_timing_log(
            malformed_path,
            output_path,
            result,
            6.0,
            prompt_record("Clone0", "question"),
            7,
        )
        timing = self._read_jsonl(timing_path)[0]
        self.assertEqual(timing["event"], "model_inference")
        self.assertEqual(timing["model"], {"name": "fixture", "path": "fixture/path"})
        self.assertEqual(timing["tokens"], {"input": 3, "output": 4, "total": 7})
        self.assertEqual(timing["load_attempts"], [{"backend": "single"}])
        self.assertEqual(timing["duration_seconds"], 6.0)

    def test_artifacts_do_not_convert_inference_results(self) -> None:
        self.assertNotIn("result_payload", vars(InferenceArtifacts))

    def test_resume_infers_only_changed_and_missing_prompts_in_current_order(self) -> None:
        prompts = (
            prompt_record("Clone0", "same"),
            prompt_record("Clone1", "changed"),
            prompt_record("Clone2", "missing"),
        )
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, prompts)
        self._write_jsonl(
            output_path,
            (
                result_record("Clone0", "same"),
                result_record("Clone1", "old prompt"),
                result_record("Clone9", "stale"),
            ),
        )

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        rows = self._read_jsonl(output_path)
        self.assertEqual(self.calls, ["changed", "missing"])
        self.assertEqual(
            [row["metadata"]["dataset_metadata"]["id"] for row in rows],
            ["scb/java/Clone0", "scb/java/Clone1", "scb/java/Clone2"],
        )
        self.assertEqual(summary.reused, 1)
        self.assertEqual(summary.prompt_mismatches, 1)
        self.assertEqual(summary.inferred, 2)
        self.assertEqual(summary.unwritten, 0)
        self.assertEqual(summary.existing_not_in_current_prompts, 1)
        self.assertEqual(
            summary.existing_not_in_current_prompt_ids,
            ("scb/java/Clone9",),
        )
        self.assertEqual(self._read_jsonl(self.root / "output.errors.jsonl"), [])

    def test_malformed_stale_results_are_errors_not_named_exclusions(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "current"),))

        valid_stale = result_record("Clone9", "valid stale")
        missing_field = result_record("Clone10", "missing field")
        missing_field.pop("generation_config")
        malformed_prompt = result_record("Clone11", "malformed prompt")
        malformed_prompt["prompt"] = {"messages": "not-a-list"}
        malformed_config = result_record("Clone12", "malformed config")
        malformed_config["generation_config"] = []
        malformed_config_value = result_record("Clone13", "malformed config value")
        malformed_config_value["generation_config"]["max_new_tokens"] = "16"
        invalid_output = result_record("Clone14", "invalid output", "Maybe")
        wrong_model_name = result_record("Clone15", "wrong model name")
        wrong_model_name["model_name"] = "other-model"
        wrong_model_path = result_record("Clone16", "wrong model path")
        wrong_model_path["model_path"] = "other/path"
        self._write_jsonl(
            output_path,
            (
                valid_stale,
                missing_field,
                malformed_prompt,
                malformed_config,
                malformed_config_value,
                invalid_output,
                wrong_model_name,
                wrong_model_path,
            ),
        )

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.existing_result_errors, 7)
        self.assertEqual(summary.existing_not_in_current_prompts, 1)
        self.assertEqual(
            summary.existing_not_in_current_prompt_ids,
            ("scb/java/Clone9",),
        )
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual(
            {error["experiment_id"] for error in errors},
            {f"scb/java/Clone{index}" for index in range(10, 17)},
        )
        self.assertTrue(
            all(error["operation"] == "validate_existing_result" for error in errors)
        )
        self.assertTrue(
            all(error["error_category"] == "invalid_existing_result" for error in errors)
        )

    def test_duplicate_existing_id_is_not_reused_and_is_reinferred(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "current"),))
        self._write_jsonl(
            output_path,
            (
                result_record("Clone0", "current", "Yes"),
                result_record("Clone0", "current", "No"),
            ),
        )

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(self.calls, ["current"])
        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.inferred, 1)
        self.assertEqual(self._read_jsonl(output_path)[0]["text"], "Yes")
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["record_index"], 2)
        self.assertEqual(errors[0]["experiment_id"], "scb/java/Clone0")
        self.assertEqual(errors[0]["operation"], "validate_existing_result")
        self.assertEqual(errors[0]["error_category"], "invalid_existing_result")
        self.assertEqual(errors[0]["error_type"], "ValueError")
        self.assertEqual(
            errors[0]["error"],
            "duplicate existing result: scb/java/Clone0",
        )

    def test_prepare_resume_carries_canonical_id_with_original_input_row(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        prompt = prompt_record("Clone0", "same")
        prompt["metadata"].pop("id")
        input_path.write_text(
            "\n" + json.dumps(prompt, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        artifacts = InferenceArtifacts(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            print_status=lambda _message: None,
        )

        plan = prepare_resume(
            input_path=input_path,
            output_path=output_path,
            task="clone_detection",
            condition="mask",
            model_name="fixture",
            model_path="fixture/path",
            artifacts=artifacts,
            error_factory=InferenceErrorFactory("fixture", "fixture/path"),
        )

        self.assertEqual(len(plan.pending), 1)
        pending = plan.pending[0]
        self.assertEqual(pending.experiment_id, "scb/java/Clone0")
        self.assertEqual(pending.input_record_index, 2)
        self.assertEqual(
            pending.payload["metadata"]["id"],
            "scb/java/Clone0",
        )
        self.assertEqual(plan.errors, ())

    def test_resume_records_invalid_model_output_in_error_sidecar(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "invalid"),))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(self._read_jsonl(output_path), [])
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual(summary.invalid_model_outputs, 1)
        self.assertEqual(summary.result_validation_errors, 0)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(errors[0]["experiment_id"], "scb/java/Clone0")
        self.assertEqual(errors[0]["operation"], "validate_inference_result")
        self.assertEqual(errors[0]["error_category"], "invalid_model_output")
        self.assertEqual(errors[0]["model_text"], "Maybe")

    def test_record_rejects_adapter_result_that_does_not_match_request(self) -> None:
        payload = prompt_record("Clone0", "same")
        expected_prompt = Prompt.from_dict({"messages": payload["input"]})
        expected_config = LLM_GENERATION_CONFIG
        mismatches = {
            "model_name": {"model_name": "other-model"},
            "model_path": {"model_path": "other/path"},
            "prompt": {"prompt": Prompt.from_text("different")},
            "generation_config": {
                "generation_config": GenerationConfig(max_new_tokens=1)
            },
        }

        for field, replacement in mismatches.items():
            with self.subTest(field=field):
                values = {
                    "text": "Yes",
                    "model_name": "fixture",
                    "model_path": "fixture/path",
                    "prompt": expected_prompt,
                    "generation_config": expected_config,
                    "metadata": {},
                    **replacement,
                }
                runner = InferenceRunner(
                    model_name="fixture",
                    model_path="fixture/path",
                    model_dir=self.root,
                    log_dir=self.root / "log",
                    infer=lambda _prompt, _config, values=values: InferenceResult(**values),
                    print_status=lambda _message: None,
                    description="fixture",
                )

                execution = runner._execute_record(
                    payload, None, None, "clone_detection", "mask", 1
                )

                self.assertIsNone(execution.result)
                self.assertEqual(
                    execution.errors[0]["error_category"],
                    "result_validation_error",
                )
                self.assertIn(field, execution.errors[0]["error"])

    def test_resume_does_not_write_adapter_result_with_wrong_model(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))

        def wrong_model(prompt: Prompt, config: GenerationConfig) -> InferenceResult:
            return InferenceResult(
                text="Yes",
                model_name="other-model",
                model_path="fixture/path",
                prompt=prompt,
                generation_config=config,
            )

        runner = InferenceRunner(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            infer=wrong_model,
            print_status=lambda _message: None,
            description="fixture",
        )

        summary = runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.result_validation_errors, 1)
        self.assertEqual(self._read_jsonl(output_path), [])
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "validate_inference_result")
        self.assertIn("model_name", error["error"])

    def test_jsonl_does_not_write_adapter_result_with_wrong_model(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        output_path.write_text("", encoding="utf-8")

        def wrong_model(prompt: Prompt, config: GenerationConfig) -> InferenceResult:
            return InferenceResult(
                text="Yes",
                model_name="other-model",
                model_path="fixture/path",
                prompt=prompt,
                generation_config=config,
            )

        runner = InferenceRunner(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            infer=wrong_model,
            print_status=lambda _message: None,
            description="fixture",
        )

        error_count = runner.run_jsonl(input_path, output_path, Namespace())

        self.assertEqual(error_count, 1)
        self.assertEqual(output_path.read_text(encoding="utf-8"), "")
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["error_category"], "result_validation_error")
        self.assertIn("model_name", error["error"])

    def test_resume_rejects_unsupported_task_before_inference(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        prompt = prompt_record("Clone0", "same")
        prompt["task"] = "unsupported_task"
        self._write_jsonl(input_path, (prompt,))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="unsupported_task",
            condition="mask",
        )

        self.assertEqual(summary.input_errors, 1)
        self.assertEqual(summary.invalid_model_outputs, 0)
        self.assertEqual(summary.result_validation_errors, 0)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(self.calls, [])
        self.assertFalse(output_path.exists())
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "validate_prompt_record")
        self.assertEqual(error["error_category"], "input_record_error")
        self.assertIn("unsupported task", error["error"])

    def test_resume_summary_counts_unregistered_error_categories(self) -> None:
        summary = resume_summary(
            input_rows=1,
            errors=[{"error_category": "unexpected_category"}],
        )

        self.assertEqual(summary.unclassified_errors, 1)

    def test_resume_after_record_receives_original_input_row(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(
            input_path,
            (
                prompt_record("Clone0", "same"),
                prompt_record("Clone1", "missing"),
            ),
        )
        self._write_jsonl(output_path, (result_record("Clone0", "same"),))
        processed_rows: list[int] = []

        self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
            after_record=lambda record_index, _args: processed_rows.append(record_index),
        )

        self.assertEqual(processed_rows, [2])

    def test_resume_records_inference_failure_and_removes_stale_result(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "explode"),))
        output_path.write_text(
            json.dumps(result_record("Clone0", "old prompt")) + "\n",
            encoding="utf-8",
        )

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.inference_errors, 1)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(output_path.read_text(encoding="utf-8"), "")
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual(errors[0]["operation"], "run_model_inference")
        self.assertEqual(errors[0]["error_type"], "RuntimeError")
        self.assertEqual(errors[0]["error"], "fixture inference failure")
        self.assertGreaterEqual(errors[0]["duration_seconds"], 0.0)

    def test_resume_keeps_six_key_reused_row_without_execution_timing(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        existing = result_record("Clone0", "same")
        existing["metadata"]["generation_seconds"] = 0.25
        self._write_jsonl(output_path, (existing,))

        self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        row = self._read_jsonl(output_path)[0]
        self.assertEqual(
            list(row),
            [
                "text",
                "model_name",
                "model_path",
                "prompt",
                "generation_config",
                "metadata",
            ],
        )
        self.assertNotIn("generation_seconds", row["metadata"])
        self.assertEqual(self.calls, [])

    def test_resume_normalizes_pair_id_only_reused_row_to_current_id(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        existing = result_record("Clone0", "same")
        dataset_metadata = existing["metadata"]["dataset_metadata"]
        dataset_metadata["pair_id"] = dataset_metadata.pop("id")
        self._write_jsonl(output_path, (existing,))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        row = self._read_jsonl(output_path)[0]
        self.assertEqual(summary.reused, 1)
        self.assertEqual(self.calls, [])
        self.assertEqual(
            row["metadata"]["dataset_metadata"]["id"], "scb/java/Clone0"
        )
        self.assertEqual(set(row), {
            "text", "model_name", "model_path", "prompt", "generation_config", "metadata"
        })

    def test_resume_compares_unknown_nested_message_fields_before_normalizing(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        existing = result_record("Clone0", "same")
        existing["prompt"]["messages"][0]["name"] = "legacy-tool"
        self._write_jsonl(output_path, (existing,))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(self.calls, ["same"])
        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.prompt_mismatches, 1)
        self.assertEqual(summary.inferred, 1)
        self.assertNotIn("name", self._read_jsonl(output_path)[0]["prompt"]["messages"][0])

    def test_resume_regenerates_row_missing_required_six_key_field(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        incomplete = result_record("Clone0", "same")
        incomplete.pop("generation_config")
        self._write_jsonl(output_path, (incomplete,))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(self.calls, ["same"])
        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.inferred, 1)
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual(errors[0]["operation"], "validate_existing_result")
        self.assertEqual(errors[0]["error_category"], "invalid_existing_result")
        self.assertEqual(
            set(self._read_jsonl(output_path)[0]),
            {
                "text",
                "model_name",
                "model_path",
                "prompt",
                "generation_config",
                "metadata",
            },
        )

    def test_resume_regenerates_row_with_malformed_saved_prompt(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        malformed = result_record("Clone0", "same")
        malformed["prompt"] = {"messages": "not-a-list"}
        self._write_jsonl(output_path, (malformed,))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(self.calls, ["same"])
        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.inferred, 1)
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual(errors[0]["operation"], "validate_existing_result")

    def test_jsonl_records_malformed_and_non_object_rows_then_continues(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        input_path.write_text(
            "not-json\n[]\n" + json.dumps(prompt_record("Clone0", "same")) + "\n",
            encoding="utf-8",
        )
        output_path.write_text("", encoding="utf-8")

        error_count = self.runner.run_jsonl(
            input_path, output_path, Namespace()
        )

        self.assertEqual(error_count, 2)
        self.assertEqual(len(self._read_jsonl(output_path)), 1)
        errors = self._read_jsonl(self.root / "output.errors.jsonl")
        self.assertEqual([item["record_index"] for item in errors], [1, 2])
        self.assertTrue(
            all(item["operation"] == "parse_jsonl_record" for item in errors)
        )

    def test_jsonl_file_read_failure_preserves_output_and_writes_sidecar(self) -> None:
        input_path = self.root / "missing.jsonl"
        output_path = self.root / "output.jsonl"
        original = "preserve canonical output\n"
        output_path.write_text(original, encoding="utf-8")
        args = Namespace(
            resume_task=None,
            condition=None,
            jsonl=True,
            input=input_path,
            output_path=output_path,
        )

        with patch.object(self.runner, "parse_args", return_value=args):
            status = self.runner.main()

        self.assertEqual(status, 1)
        self.assertEqual(output_path.read_text(encoding="utf-8"), original)
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "read_jsonl_input")
        self.assertEqual(error["error_category"], "input_read_error")
        self.assertEqual(error["error_type"], "FileNotFoundError")
        self.assertIn(str(input_path), error["error"])

    def test_resume_file_read_failure_preserves_output_and_writes_sidecar(self) -> None:
        input_path = self.root / "missing.jsonl"
        output_path = self.root / "output.jsonl"
        original = json.dumps(result_record("Clone0", "same")) + "\n"
        output_path.write_text(original, encoding="utf-8")

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.input_errors, 1)
        self.assertEqual(output_path.read_text(encoding="utf-8"), original)
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "read_jsonl_input")
        self.assertEqual(error["error_category"], "input_read_error")
        self.assertEqual(error["error_type"], "FileNotFoundError")
        self.assertIn(str(input_path), error["error"])

    def test_jsonl_records_missing_experiment_id_without_erroring_twice(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        prompt = prompt_record("Clone0", "same")
        prompt["metadata"].pop("id")
        prompt["metadata"].pop("pair_id")
        self._write_jsonl(input_path, (prompt,))
        output_path.write_text("", encoding="utf-8")

        error_count = self.runner.run_jsonl(
            input_path, output_path, Namespace()
        )

        self.assertEqual(error_count, 1)
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertIsNone(error["experiment_id"])
        self.assertEqual(error["record_index"], 1)
        self.assertEqual(error["operation"], "validate_prompt_record")

    def test_jsonl_accepts_pair_id_only_legacy_prompt_and_writes_current_id(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        prompt = prompt_record("Clone0", "same")
        prompt["metadata"].pop("id")
        self._write_jsonl(input_path, (prompt,))
        output_path.write_text("", encoding="utf-8")

        error_count = self.runner.run_jsonl(
            input_path, output_path, Namespace()
        )

        self.assertEqual(error_count, 0)
        row = self._read_jsonl(output_path)[0]
        self.assertEqual(
            row["metadata"]["dataset_metadata"]["id"],
            "scb/java/Clone0",
        )

    def test_jsonl_preserves_raw_oss_text_whitespace(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))

        def infer_with_whitespace(
            prompt: Prompt, config: GenerationConfig
        ) -> InferenceResult:
            return InferenceResult(
                text=" \n Yes \t",
                model_name="fixture",
                model_path="fixture/path",
                prompt=prompt,
                generation_config=config,
            )

        runner = InferenceRunner(
            model_name="fixture",
            model_path="fixture/path",
            model_dir=self.root,
            log_dir=self.root / "log",
            infer=infer_with_whitespace,
            print_status=lambda _message: None,
            description="fixture",
        )

        error_count = runner.run_jsonl(input_path, output_path, Namespace())

        self.assertEqual(error_count, 0)
        self.assertEqual(self._read_jsonl(output_path)[0]["text"], " \n Yes \t")

    def test_single_invalid_output_is_written_only_to_error_sidecar(self) -> None:
        input_path = self.root / "prompt.json"
        output_path = self.root / "output.jsonl"
        input_path.write_text(
            json.dumps(prompt_record("Clone0", "invalid")), encoding="utf-8"
        )

        error_count = self.runner.run_single(
            input_path, output_path, Namespace()
        )

        self.assertEqual(error_count, 1)
        self.assertFalse(output_path.exists())
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "validate_inference_result")
        self.assertEqual(error["model_text"], "Maybe")

    def test_single_malformed_json_is_written_to_error_sidecar(self) -> None:
        input_path = self.root / "prompt.json"
        output_path = self.root / "output.jsonl"
        input_path.write_text("not-json", encoding="utf-8")

        error_count = self.runner.run_single(input_path, output_path, Namespace())

        self.assertEqual(error_count, 1)
        self.assertFalse(output_path.exists())
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "parse_single_record")
        self.assertEqual(error["record_index"], 1)

    def test_resume_malformed_prompt_preserves_output_and_writes_sidecar(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        original = json.dumps(result_record("Clone0", "same")) + "\n"
        output_path.write_text(original, encoding="utf-8")
        input_path.write_text("not-json\n", encoding="utf-8")

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.input_errors, 1)
        self.assertEqual(output_path.read_text(encoding="utf-8"), original)
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "parse_prompt_record")

    def test_resume_records_bad_prompt_and_continues_valid_prompt(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        original = json.dumps(result_record("Clone9", "existing")) + "\n"
        output_path.write_text(original, encoding="utf-8")
        input_path.write_text(
            "not-json\n" + json.dumps(prompt_record("Clone0", "same")) + "\n",
            encoding="utf-8",
        )

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.input_errors, 1)
        self.assertEqual(summary.inferred, 1)
        self.assertEqual(self.calls, ["same"])
        self.assertEqual(output_path.read_text(encoding="utf-8"), original)
        partial = self.root / "output.partial.jsonl"
        self.assertEqual(len(self._read_jsonl(partial)), 1)
        self.assertEqual(
            self._read_jsonl(partial)[0]["metadata"]["dataset_metadata"]["id"],
            "scb/java/Clone0",
        )

    def test_jsonl_rejects_conflicting_relative_path_before_inference(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        prompt = prompt_record("Clone0", "same")
        prompt["metadata"]["relative_path"] = "Clone1"
        self._write_jsonl(input_path, (prompt,))

        error_count = self.runner.run_jsonl(input_path, output_path, Namespace())

        self.assertEqual(error_count, 1)
        self.assertEqual(self.calls, [])
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "validate_prompt_record")
        self.assertIn("relative_path does not match", error["error"])

    def test_stdout_failure_is_persisted_under_log_directory(self) -> None:
        input_path = self.root / "prompt.json"
        input_path.write_text(
            json.dumps(prompt_record("Clone0", "invalid")), encoding="utf-8"
        )

        error_count = self.runner.run_single(input_path, None, Namespace())

        self.assertEqual(error_count, 1)
        error_paths = list((self.root / "log").glob("errors_*.jsonl"))
        self.assertEqual(len(error_paths), 1)
        self.assertEqual(self._read_jsonl(error_paths[0])[0]["model_text"], "Maybe")

    def test_resume_regenerates_after_malformed_existing_json(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        output_path.write_text("not-json\n", encoding="utf-8")

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.existing_result_errors, 1)
        self.assertEqual(summary.inferred, 1)
        self.assertEqual(self.calls, ["same"])
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["operation"], "parse_existing_result")

    def test_empty_prompt_replaces_invalid_existing_output_and_reports_summary(
        self,
    ) -> None:
        expected_status = (
            "resume summary: input_rows=0 input_errors=0 "
            "existing_result_errors=1 inference_errors=0 "
            "invalid_model_outputs=0 result_validation_errors=0 "
            "artifact_errors=0 reused=0 unclassified_errors=0 "
            "mismatches=0 inferred=0 unwritten=0 written=0 "
            "existing_not_in_current_prompts=0 "
            "existing_not_in_current_prompt_ids=()"
        )
        cases = {
            "malformed": "not-json\n",
            "duplicate": "".join(
                json.dumps(result_record("Clone0", "same")) + "\n"
                for _ in range(2)
            ),
        }
        for name, existing_output in cases.items():
            with self.subTest(name=name):
                input_path = self.root / f"{name}-prompts.jsonl"
                output_path = self.root / f"{name}-output.jsonl"
                input_path.write_text("", encoding="utf-8")
                output_path.write_text(existing_output, encoding="utf-8")
                statuses: list[str] = []
                runner = InferenceRunner(
                    model_name="fixture",
                    model_path="fixture/path",
                    model_dir=self.root,
                    log_dir=self.root / "log",
                    infer=self.runner.infer,
                    print_status=statuses.append,
                    description="fixture",
                )

                summary = runner.run_jsonl_resumable(
                    input_path,
                    output_path,
                    Namespace(),
                    task="clone_detection",
                    condition="mask",
                )

                self.assertEqual(output_path.read_text(encoding="utf-8"), "")
                self.assertEqual(summary.input_rows, 0)
                self.assertEqual(summary.input_errors, 0)
                self.assertEqual(summary.existing_result_errors, 1)
                self.assertEqual(summary.reused, 0)
                self.assertEqual(summary.inferred, 0)
                self.assertEqual(summary.unwritten, 0)
                self.assertEqual(summary.written, 0)
                self.assertEqual(statuses, [expected_status])
                error_path = output_path.with_name(
                    f"{output_path.stem}.errors.jsonl"
                )
                self.assertEqual(len(self._read_jsonl(error_path)), 1)

    def test_resume_rejects_other_condition_and_records_regeneration(self) -> None:
        input_path = self.root / "prompts.jsonl"
        output_path = self.root / "output.jsonl"
        self._write_jsonl(input_path, (prompt_record("Clone0", "same"),))
        existing = result_record("Clone0", "same")
        existing["metadata"]["dataset_metadata"]["condition"] = "original"
        self._write_jsonl(output_path, (existing,))

        summary = self.runner.run_jsonl_resumable(
            input_path,
            output_path,
            Namespace(),
            task="clone_detection",
            condition="mask",
        )

        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.inferred, 1)
        self.assertEqual(summary.existing_result_errors, 1)
        self.assertEqual(self.calls, ["same"])
        error = self._read_jsonl(self.root / "output.errors.jsonl")[0]
        self.assertEqual(error["error_category"], "invalid_existing_result")
        self.assertIn("does not match requested condition", error["error"])

    @staticmethod
    def _write_jsonl(path: Path, rows: tuple[dict[str, object], ...]) -> None:
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, object]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    unittest.main()
