from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

ADAPTER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADAPTER_DIR))

from batch_core import (
    PreparedBatch,
    merge_batch_output,
    prepare_batch,
    write_prepared_batch,
)
from batch_cli import main as batch_main
import batch_cli
from inference.adapters.runtime.inference_artifacts import InferenceArtifacts
from inference.adapters.runtime.inference_contract import normalize_prompt_record
from inference.adapters.runtime.inference_errors import InferenceErrorFactory
from inference.adapters.runtime.resume import prepare_resume
from rename.good_name.prompts import build_method_naming_record


MODEL = "gpt-5.6-sol"
LEGACY_RESULT_KEYS = {
    "text",
    "model_name",
    "model_path",
    "prompt",
    "generation_config",
    "metadata",
}


def clone_prompt(
    request_id: str,
    experiment_id: str,
    content: str,
) -> dict[str, object]:
    return {
        "id": request_id,
        "task": "clone_detection",
        "prompt_variant": "type4_clone_definition_prompt",
        "input": [{"role": "user", "content": content}],
        "metadata": {
            "id": experiment_id,
            "dataset": "scb",
            "language": "java",
            "condition": "original",
            "pair_id": experiment_id,
        },
    }


def additional_prompt(
    request_id: str,
    experiment_id: str,
    content: str,
    experiment: str = "name_only",
) -> dict[str, object]:
    prompt = clone_prompt(request_id, experiment_id, content)
    prompt["metadata"] = {
        **prompt["metadata"],
        "condition": experiment,
    }
    return prompt


def method_naming_prompt() -> dict[str, object]:
    source_id = "scb/java/Clone0"
    code = "int method_0(int value) { return value + 1; }"
    return build_method_naming_record(
        {"dataset": "scb", "language": "java", "condition": "mask"},
        {
            "name": "method_0",
            "code": code,
            "code_hash": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "source_pair_id": source_id,
            "source_method_index": 0,
        },
        "mask-manifest",
    ).to_dict()


def legacy_result(experiment_id: str, content: str, text: str = "No") -> dict[str, object]:
    return {
        "text": text,
        "model_name": MODEL,
        "model_path": "openai:responses",
        "prompt": {"messages": [{"role": "user", "content": content}]},
        "generation_config": {
            "max_new_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
        },
        "metadata": {
            "dataset_metadata": {
                "id": experiment_id,
                "pair_id": experiment_id,
                "dataset": "scb",
                "language": "java",
                "condition": "original",
            }
        },
    }


def batch_response(
    custom_id: str,
    text: str,
    *,
    response_id: str | None = None,
) -> dict[str, object]:
    return {
        "custom_id": custom_id,
        "error": None,
        "response": {
            "status_code": 200,
            "request_id": f"request-{custom_id}",
            "body": {
                "id": response_id or f"response-{custom_id}",
                "status": "completed",
                "model": MODEL,
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": text}],
                    }
                ],
                "usage": {
                    "input_tokens": 101,
                    "output_tokens": 1,
                    "total_tokens": 102,
                },
            },
        },
    }


class FakeFiles:
    def __init__(self, calls: list[tuple[object, ...]]) -> None:
        self.calls = calls
        self.downloads = {
            "file-output": b'{"custom_id":"request-a","response":{}}\n',
            "file-error": b'{"custom_id":"request-b","error":{}}\n',
        }

    def create(self, *, file: object, purpose: str) -> object:
        payload = file.read()
        self.calls.append(("files.create", payload, purpose))
        return SimpleNamespace(id="file-input")

    def content(self, file_id: str) -> bytes:
        self.calls.append(("files.content", file_id))
        return self.downloads[file_id]


class FakeBatches:
    def __init__(self, calls: list[tuple[object, ...]]) -> None:
        self.calls = calls

        self.retrieved_input_file_id = "file-input"
        self.retrieved_endpoint = "/v1/responses"
        self.retrieved_output_file_id = "file-output"
        self.retrieved_error_file_id = "file-error"

    def create(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        completion_window: str,
    ) -> object:
        self.calls.append(
            (
                "batches.create",
                input_file_id,
                endpoint,
                completion_window,
            )
        )
        return SimpleNamespace(
            id="batch-123",
            status="validating",
            endpoint=endpoint,
            input_file_id=input_file_id,
            output_file_id=None,
            error_file_id=None,
        )

    def retrieve(self, batch_id: str) -> object:
        self.calls.append(("batches.retrieve", batch_id))
        return SimpleNamespace(
            id=batch_id,
            status="completed",
            endpoint=self.retrieved_endpoint,
            input_file_id=self.retrieved_input_file_id,
            output_file_id=self.retrieved_output_file_id,
            error_file_id=self.retrieved_error_file_id,
        )


class FakeOpenAI:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.files = FakeFiles(self.calls)
        self.batches = FakeBatches(self.calls)


def write_cli_prepared(prepared: PreparedBatch, work_dir: Path) -> None:
    destination = batch_cli.MODEL_OUTPUT_ROOT / str(prepared.manifest[0]["destination"])
    scope = batch_cli._prepared_scope(
        work_dir, destination, MODEL, batch_cli.MODEL_OUTPUT_ROOT
    )
    bound = batch_cli._bind_prepared_batch(prepared, scope)
    write_prepared_batch(bound, work_dir)
    batch_cli._atomic_write_bytes(
        work_dir / batch_cli.PREPARED_STATE_NAME,
        batch_cli._json_bytes(scope),
    )


class MethodNamingIdentityIntegrationTest(unittest.TestCase):
    def test_generated_prompt_uses_method_id_across_runtime_and_gpt_contracts(self) -> None:
        source_id = "fixture/java/nested/Clone0"
        code = "int method_0(int value) { return value + 1; }"
        prompt = build_method_naming_record(
            {"dataset": "fixture", "language": "java", "condition": "mask"},
            {
                "name": "method_0",
                "code": code,
                "code_hash": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "source_pair_id": source_id,
                "source_method_index": 0,
            },
            "mask-manifest",
        ).to_dict()
        method_id = f"{source_id}::0"

        normalized = normalize_prompt_record(prompt)
        self.assertEqual(normalized["id"], prompt["id"])
        self.assertEqual(normalized["metadata"]["id"], method_id)

        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            input_path = root_path / "prompts.jsonl"
            output_path = root_path / "runtime.jsonl"
            input_path.write_text(
                json.dumps(prompt, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            plan = prepare_resume(
                input_path=input_path,
                output_path=output_path,
                task="method_naming",
                condition="mask",
                model_name=MODEL,
                model_path="openai:responses",
                artifacts=InferenceArtifacts(
                    MODEL,
                    "openai:responses",
                    root_path,
                    root_path / "log",
                    lambda _message: None,
                ),
                error_factory=InferenceErrorFactory(MODEL, "openai:responses"),
            )
            self.assertEqual(plan.errors, ())
            self.assertEqual(plan.pending[0].experiment_id, method_id)

            prepared = prepare_batch([prompt], [], MODEL, "mask")
            self.assertEqual(prepared.manifest[0]["experiment_id"], method_id)
            destination = root_path / str(prepared.manifest[0]["destination"])
            summary = merge_batch_output(
                prepared.manifest,
                [batch_response(str(prompt["id"]), "calculateValue")],
                [],
                destination,
                [prompt],
                MODEL,
            )
            rows = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(summary.written, 1)
        self.assertEqual(set(rows[0]), LEGACY_RESULT_KEYS)
        self.assertEqual(rows[0]["metadata"]["dataset_metadata"]["id"], method_id)


class BatchPreparationTest(unittest.TestCase):
    def test_prepare_routes_additional_prompt_to_additional_relative_destination(
        self,
    ) -> None:
        prompt = additional_prompt(
            "request-a",
            "scb/java/Clone0",
            "evaluate",
        )

        prepared = prepare_batch([prompt], [], MODEL, "name_only")

        self.assertEqual(
            prepared.manifest[0]["destination"],
            "name_only/scb/java/type4_clone_definition_prompt.jsonl",
        )

    def test_prepare_omits_only_same_id_same_prompt(self) -> None:
        same_prompt = clone_prompt("request-a", "scb/java/Clone0", "same")
        changed_prompt = clone_prompt("request-b", "scb/java/Clone1", "changed")
        missing_prompt = clone_prompt("request-c", "scb/java/Clone2", "missing")

        prepared = prepare_batch(
            prompts=[same_prompt, changed_prompt, missing_prompt],
            existing=[
                legacy_result("scb/java/Clone0", "same"),
                legacy_result("scb/java/Clone1", "old"),
            ],
            model=MODEL,
            condition="original",
        )

        self.assertEqual(
            [row["custom_id"] for row in prepared.requests],
            ["request-b", "request-c"],
        )
        self.assertEqual(prepared.reused_ids, ("scb/java/Clone0",))
        self.assertEqual(prepared.prompt_mismatch_ids, ("scb/java/Clone1",))

    def test_prepare_reports_existing_ids_absent_from_current_prompts(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "current")

        prepared = prepare_batch(
            [prompt],
            [
                legacy_result("scb/java/nested/Clone10", "stale-b"),
                legacy_result("scb/java/Clone9", "stale-a"),
            ],
            MODEL,
            "original",
        )

        self.assertEqual(
            prepared.existing_not_in_current_prompt_ids,
            ("scb/java/Clone9", "scb/java/nested/Clone10"),
        )
        self.assertEqual(
            prepared.summary(),
            {
                "requests": 1,
                "reused": 0,
                "prompt_mismatches": 0,
                "existing_not_in_current_prompts": 2,
                "existing_not_in_current_prompt_ids": [
                    "scb/java/Clone9",
                    "scb/java/nested/Clone10",
                ],
            },
        )

    def test_prepare_rejects_row_missing_required_six_key_field(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "same")
        incomplete = legacy_result("scb/java/Clone0", "same")
        incomplete.pop("generation_config")

        with self.assertRaisesRegex(ValueError, "missing keys: generation_config"):
            prepare_batch([prompt], [incomplete], MODEL, "original")

    def test_prepare_rejects_row_with_malformed_saved_prompt(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "same")
        malformed = legacy_result("scb/java/Clone0", "same")
        malformed["prompt"] = {"messages": "not-a-list"}

        with self.assertRaisesRegex(ValueError, "invalid prompt"):
            prepare_batch([prompt], [malformed], MODEL, "original")

    def test_prepare_rejects_prompt_outside_requested_condition(self) -> None:
        original = clone_prompt("request-a", "scb/java/Clone0", "original")
        masked = clone_prompt("request-b", "scb/java/Clone1", "masked")
        masked["metadata"] = {**masked["metadata"], "condition": "mask"}

        with self.assertRaisesRegex(
            ValueError,
            "prompt condition 'mask' does not match requested condition 'original'",
        ):
            prepare_batch([original, masked], [], MODEL, "original")

    def test_prepare_rejects_generation_config_outside_fixed_protocol(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prompt["generation_config"] = {
            "max_new_tokens": 32,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
        }

        with self.assertRaisesRegex(ValueError, "fixed experiment generation_config"):
            prepare_batch([prompt], [], MODEL, "original")

    def test_prepare_builds_responses_rows_and_merge_manifest(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")

        prepared = prepare_batch([prompt], [], MODEL, "original")

        self.assertEqual(
            prepared.requests,
            (
                {
                    "custom_id": "request-a",
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": MODEL,
                        "input": [{"role": "user", "content": "evaluate"}],
                        "max_output_tokens": 16,
                        "reasoning": {"effort": "none"},
                    },
                },
            ),
        )
        self.assertEqual(
            prepared.manifest,
            (
                {
                    "custom_id": "request-a",
                    "model": MODEL,
                    "experiment_id": "scb/java/Clone0",
                    "task": "clone_detection",
                    "condition": "original",
                    "prompt": [{"role": "user", "content": "evaluate"}],
                    "destination": (
                        "scb/java/original/type4_clone_definition_prompt.jsonl"
                    ),
                    "destination_binding": {
                        "adapter": "closed/gpt-5_6_sol",
                        "path": (
                            "scb/java/original/"
                            "type4_clone_definition_prompt.jsonl"
                        ),
                    },
                },
            ),
        )
        self.assertEqual(
            prepared.summary(),
            {
                "requests": 1,
                "reused": 0,
                "prompt_mismatches": 0,
                "existing_not_in_current_prompts": 0,
                "existing_not_in_current_prompt_ids": [],
            },
        )

    def test_write_prepared_batch_is_deterministic(self) -> None:
        prepared = prepare_batch(
            [
                clone_prompt("request-b", "scb/java/Clone1", "first"),
                clone_prompt("request-a", "scb/java/Clone0", "second"),
            ],
            [],
            MODEL,
            "original",
        )

        with tempfile.TemporaryDirectory() as root:
            work_dir = Path(root) / "work"
            write_prepared_batch(prepared, work_dir)
            first = {
                name: (work_dir / name).read_bytes()
                for name in ("input.jsonl", "manifest.jsonl", "summary.json")
            }
            write_prepared_batch(prepared, work_dir)
            second = {
                name: (work_dir / name).read_bytes()
                for name in ("input.jsonl", "manifest.jsonl", "summary.json")
            }

            self.assertEqual(first, second)
            input_rows = [json.loads(line) for line in first["input.jsonl"].splitlines()]
            self.assertEqual(
                [row["custom_id"] for row in input_rows],
                ["request-b", "request-a"],
            )
            self.assertEqual(
                first["summary.json"],
                (
                    b'{"existing_not_in_current_prompt_ids": [], '
                    b'"existing_not_in_current_prompts": 0, '
                    b'"prompt_mismatches": 0, "requests": 2, "reused": 0}\n'
                ),
            )

    def test_write_rejects_duplicate_custom_ids_before_creating_files(self) -> None:
        request = {
            "custom_id": "duplicate",
            "method": "POST",
            "url": "/v1/responses",
            "body": {},
        }
        manifest = {
            "custom_id": "duplicate",
            "experiment_id": "scb/java/Clone0",
            "task": "clone_detection",
            "condition": "original",
            "prompt": [],
            "destination": "scb/java/original/fixture.jsonl",
        }
        prepared = PreparedBatch(
            requests=(request, dict(request)),
            manifest=(manifest, dict(manifest)),
            reused_ids=(),
            prompt_mismatch_ids=(),
            existing_not_in_current_prompt_ids=(),
        )

        with tempfile.TemporaryDirectory() as root:
            work_dir = Path(root) / "work"
            with self.assertRaisesRegex(ValueError, "duplicate custom_id"):
                write_prepared_batch(prepared, work_dir)
            self.assertFalse(work_dir.exists())


    def test_write_rejects_non_string_custom_id_before_creating_files(
        self,
    ) -> None:
        request = {
            "custom_id": None,
            "method": "POST",
            "url": "/v1/responses",
            "body": {},
        }
        manifest = {
            "custom_id": None,
            "model": MODEL,
            "experiment_id": "scb/java/Clone0",
            "task": "clone_detection",
            "condition": "original",
            "prompt": [],
            "destination": "scb/java/original/fixture.jsonl",
        }
        prepared = PreparedBatch(
            requests=(request,),
            manifest=(manifest,),
            reused_ids=(),
            prompt_mismatch_ids=(),
            existing_not_in_current_prompt_ids=(),
        )

        with tempfile.TemporaryDirectory() as root:
            work_dir = Path(root) / "work"
            with self.assertRaisesRegex(ValueError, "custom_id"):
                write_prepared_batch(prepared, work_dir)
            self.assertFalse(work_dir.exists())


    def test_prepare_rejects_non_string_prompt_id(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prompt["id"] = None

        with self.assertRaisesRegex(ValueError, "custom_id"):
            prepare_batch([prompt], [], MODEL, "original")

    def test_prepare_rejects_duplicate_canonical_experiment_id(self) -> None:
        first = clone_prompt("request-a", "scb/java/Clone0", "first")
        duplicate = clone_prompt("request-b", "scb/java/Clone0", "second")

        with self.assertRaisesRegex(ValueError, "duplicate.*experiment"):
            prepare_batch([first, duplicate], [], MODEL, "original")


class BatchMergeTest(unittest.TestCase):
    def test_merge_records_invalid_existing_result_in_error_sidecar(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "same")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        incomplete = legacy_result("scb/java/Clone0", "same")
        incomplete.pop("generation_config")

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [],
                [incomplete],
                destination,
                [prompt],
                MODEL,
            )
            errors = [
                json.loads(line)
                for line in destination.with_name(
                    "type4_clone_definition_prompt.errors.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(summary.existing_result_errors, 1)
        self.assertEqual(summary.unwritten, 1)
        existing_error = next(
            item for item in errors if item["operation"] == "validate_existing_result"
        )
        self.assertEqual(existing_error["error_category"], "invalid_existing_result")

    def test_duplicate_existing_id_is_not_reused_without_fresh_response(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "same")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        existing = [
            legacy_result("scb/java/Clone0", "same", "No"),
            legacy_result("scb/java/Clone0", "same", "Yes"),
        ]

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [],
                existing,
                destination,
                [prompt],
                MODEL,
            )
            rows = destination.read_text(encoding="utf-8").splitlines()
            errors = [
                json.loads(line)
                for line in destination.with_name(
                    "type4_clone_definition_prompt.errors.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(rows, [])
        self.assertEqual(summary.written, 0)
        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.unwritten, 1)
        duplicate = next(
            item
            for item in errors
            if item["error"] == "duplicate existing result: scb/java/Clone0"
        )
        self.assertEqual(duplicate["record_index"], 2)
        self.assertEqual(duplicate["experiment_id"], "scb/java/Clone0")
        self.assertEqual(duplicate["operation"], "validate_existing_result")
        self.assertEqual(duplicate["error_category"], "invalid_existing_result")
        self.assertEqual(duplicate["error_type"], "ValueError")

    def test_merge_reports_existing_ids_absent_from_current_prompts(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "current")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        existing = [
            legacy_result("scb/java/nested/Clone10", "stale-b"),
            legacy_result("scb/java/Clone9", "stale-a"),
        ]

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [batch_response("request-a", "No")],
                existing,
                destination,
                [prompt],
                MODEL,
            )

        self.assertEqual(summary.existing_not_in_current_prompts, 2)
        self.assertEqual(
            summary.existing_not_in_current_prompt_ids,
            ("scb/java/Clone9", "scb/java/nested/Clone10"),
        )
        self.assertEqual(summary.written, 1)

    def test_malformed_stale_results_are_errors_not_named_exclusions(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "current")
        prepared = prepare_batch([prompt], [], MODEL, "original")

        valid_stale = legacy_result("scb/java/Clone9", "valid stale")
        missing_field = legacy_result("scb/java/Clone10", "missing field")
        missing_field.pop("generation_config")
        malformed_prompt = legacy_result("scb/java/Clone11", "malformed prompt")
        malformed_prompt["prompt"] = {"messages": "not-a-list"}
        malformed_config = legacy_result("scb/java/Clone12", "malformed config")
        malformed_config["generation_config"] = []
        malformed_config_value = legacy_result(
            "scb/java/Clone13", "malformed config value"
        )
        malformed_config_value["generation_config"]["max_new_tokens"] = "16"
        invalid_output = legacy_result("scb/java/Clone14", "invalid output", "Maybe")
        wrong_model_name = legacy_result("scb/java/Clone15", "wrong model name")
        wrong_model_name["model_name"] = "other-model"
        wrong_model_path = legacy_result("scb/java/Clone16", "wrong model path")
        wrong_model_path["model_path"] = "other/path"
        existing = [
            valid_stale,
            missing_field,
            malformed_prompt,
            malformed_config,
            malformed_config_value,
            invalid_output,
            wrong_model_name,
            wrong_model_path,
        ]

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [batch_response("request-a", "No")],
                existing,
                destination,
                [prompt],
                MODEL,
            )
            errors = [
                json.loads(line)
                for line in destination.with_name(
                    "type4_clone_definition_prompt.errors.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(summary.existing_result_errors, 7)
        self.assertEqual(summary.existing_not_in_current_prompts, 1)
        self.assertEqual(
            summary.existing_not_in_current_prompt_ids,
            ("scb/java/Clone9",),
        )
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

    def test_fresh_gpt_response_text_is_trimmed(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "current")
        prepared = prepare_batch([prompt], [], MODEL, "original")

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            merge_batch_output(
                prepared.manifest,
                [batch_response("request-a", " \n Yes \t")],
                [],
                destination,
                [prompt],
                MODEL,
            )
            row = json.loads(destination.read_text(encoding="utf-8"))

        self.assertEqual(row["text"], "Yes")

    def test_reused_gpt_response_text_is_trimmed(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "current")
        existing = [legacy_result("scb/java/Clone0", "current", " \n No \t")]
        prepared = prepare_batch([prompt], existing, MODEL, "original")

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [],
                existing,
                destination,
                [prompt],
                MODEL,
            )
            row = json.loads(destination.read_text(encoding="utf-8"))

        self.assertEqual(summary.reused, 1)
        self.assertEqual(row["text"], "No")

    def test_merge_writes_legacy_rows_in_current_prompt_order_without_timing(
        self,
    ) -> None:
        prompts = [
            clone_prompt("request-a", "scb/java/Clone0", "reuse"),
            clone_prompt("request-b", "scb/java/Clone1", "new-b"),
            clone_prompt("request-c", "scb/java/Clone2", "new-c"),
        ]
        existing = [
            legacy_result("scb/java/Clone0", "reuse", "No"),
            legacy_result("scb/java/Clone1", "stale", "No"),
        ]
        reused_metadata = existing[0]["metadata"]["dataset_metadata"]
        reused_metadata["pair_id"] = reused_metadata.pop("id")
        existing[0]["metadata"]["generation_seconds"] = 12.5
        prepared = prepare_batch(prompts, existing, MODEL, "original")
        responses = [
            batch_response("request-c", "No"),
            batch_response("request-b", "Yes", response_id="response-b"),
        ]

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                responses,
                existing,
                destination,
                prompts,
                MODEL,
            )
            rows = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(
            [row["metadata"]["dataset_metadata"]["id"] for row in rows],
            ["scb/java/Clone0", "scb/java/Clone1", "scb/java/Clone2"],
        )
        self.assertTrue(all(set(row) == LEGACY_RESULT_KEYS for row in rows))
        self.assertNotIn("generation_seconds", rows[0]["metadata"])
        self.assertEqual(rows[1]["metadata"]["response_id"], "response-b")
        self.assertEqual(rows[1]["metadata"]["request_id"], "request-request-b")
        self.assertEqual(rows[1]["metadata"]["input_tokens"], 101)
        self.assertEqual(summary.written, 3)
        self.assertEqual(summary.reused, 1)
        self.assertEqual(summary.succeeded, 2)
        self.assertEqual(summary.existing_result_errors, 0)
        self.assertEqual(summary.response_errors, 0)
        self.assertEqual(summary.missing_responses, 0)
        self.assertEqual(summary.unwritten, 0)

    def test_merge_rejects_unknown_custom_id_without_replacing_destination(
        self,
    ) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prepared = prepare_batch([prompt], [], MODEL, "original")

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            destination.parent.mkdir(parents=True)
            destination.write_text("original destination\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "unknown custom_id"):
                merge_batch_output(
                    prepared.manifest,
                    [batch_response("unknown", "Yes")],
                    [],
                    destination,
                    [prompt],
                    MODEL,
                )

            self.assertEqual(
                destination.read_text(encoding="utf-8"), "original destination\n"
            )

    def test_merge_rejects_duplicate_custom_id(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        response = batch_response("request-a", "Yes")

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            with self.assertRaisesRegex(ValueError, "duplicate custom_id"):
                merge_batch_output(
                    prepared.manifest,
                    [response, response],
                    [],
                    destination,
                    [prompt],
                    MODEL,
                )
            self.assertFalse(destination.exists())

    def test_success_envelope_requires_explicit_null_error(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        response = batch_response("request-a", "Yes")
        response.pop("error")
        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [response],
                [],
                destination,
                [prompt],
                MODEL,
            )
            output = destination.read_text(encoding="utf-8")
            errors = [
                json.loads(line)
                for line in destination.with_name(
                    "type4_clone_definition_prompt.errors.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(summary.succeeded, 0)
        self.assertEqual(summary.response_errors, 1)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(output, "")
        self.assertEqual(errors[0]["operation"], "decode_batch_response")
        self.assertEqual(errors[0]["error_category"], "invalid_batch_response")
        self.assertIn("missing the error field", errors[0]["error"])

    def test_success_envelope_requires_request_id(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        response = batch_response("request-a", "Yes")
        response["response"].pop("request_id")
        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [response],
                [],
                destination,
                [prompt],
                MODEL,
            )
            output = destination.read_text(encoding="utf-8")

        self.assertEqual(summary.succeeded, 0)
        self.assertEqual(summary.response_errors, 1)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(output, "")

    def test_success_envelope_requires_official_field_types(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        wrong_error = batch_response("request-a", "Yes")
        wrong_error["error"] = "not-null"
        wrong_response = batch_response("request-a", "Yes")
        wrong_response["response"] = None
        wrong_status = batch_response("request-a", "Yes")
        wrong_status["response"]["status_code"] = "200"
        float_status = batch_response("request-a", "Yes")
        float_status["response"]["status_code"] = 200.0
        bool_status = batch_response("request-a", "Yes")
        bool_status["response"]["status_code"] = True
        wrong_request_id = batch_response("request-a", "Yes")
        wrong_request_id["response"]["request_id"] = 123
        wrong_body = batch_response("request-a", "Yes")
        wrong_body["response"]["body"] = []
        cases = (
            ("error", wrong_error),
            ("response", wrong_response),
            ("status_code", wrong_status),
            ("float_status_code", float_status),
            ("bool_status_code", bool_status),
            ("request_id", wrong_request_id),
            ("body", wrong_body),
        )

        for name, response in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                destination = (
                    Path(root)
                    / "scb/java/original/type4_clone_definition_prompt.jsonl"
                )
                summary = merge_batch_output(
                    prepared.manifest,
                    [response],
                    [],
                    destination,
                    [prompt],
                    MODEL,
                )
                self.assertEqual(
                    (summary.succeeded, summary.response_errors, summary.unwritten),
                    (0, 1, 1),
                )

    def test_response_envelope_requires_custom_id(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prepared = prepare_batch([prompt], [], MODEL, "original")
        response = batch_response("request-a", "Yes")
        response.pop("custom_id")
        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            with self.assertRaisesRegex(ValueError, "custom_id"):
                merge_batch_output(
                    prepared.manifest,
                    [response],
                    [],
                    destination,
                    [prompt],
                    MODEL,
                )
            self.assertFalse(destination.exists())

    def test_failed_and_missing_responses_keep_only_matching_existing_rows(
        self,
    ) -> None:
        prompts = [
            clone_prompt("request-a", "scb/java/Clone0", "matching"),
            clone_prompt("request-b", "scb/java/Clone1", "current"),
            clone_prompt("request-c", "scb/java/Clone2", "missing"),
        ]
        existing = [
            legacy_result("scb/java/Clone0", "matching", "No"),
            legacy_result("scb/java/Clone1", "stale", "Yes"),
        ]
        prepared = prepare_batch(prompts, [], MODEL, "original")
        failed_response = {
            "custom_id": "request-a",
            "error": {"code": "server_error", "message": "retry later"},
            "response": None,
        }

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [failed_response],
                existing,
                destination,
                prompts,
                MODEL,
            )
            rows = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]
            errors = [
                json.loads(line)
                for line in destination.with_name(
                    "type4_clone_definition_prompt.errors.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(
            [row["metadata"]["dataset_metadata"]["id"] for row in rows],
            ["scb/java/Clone0"],
        )
        self.assertEqual(summary.written, 1)
        self.assertEqual(summary.reused, 1)
        self.assertEqual(summary.succeeded, 0)
        self.assertEqual(summary.response_errors, 1)
        self.assertEqual(summary.missing_responses, 2)
        self.assertEqual(summary.unwritten, 2)
        self.assertEqual(len(errors), 3)
        self.assertEqual(errors[0]["custom_id"], "request-a")
        self.assertIn("server_error", errors[0]["error"])
        self.assertEqual(
            [error["error_category"] for error in errors[1:]],
            ["missing_batch_response", "missing_batch_response"],
        )

    def test_missing_response_does_not_reuse_existing_row_with_extra_key(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "matching")
        existing = legacy_result("scb/java/Clone0", "matching", "No")
        existing["obsolete_extra"] = True
        prepared = prepare_batch([prompt], [], MODEL, "original")

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [],
                [existing],
                destination,
                [prompt],
                MODEL,
            )

        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.existing_result_errors, 1)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(summary.written, 0)

    def test_failed_response_does_not_raise_or_reuse_malformed_message_element(
        self,
    ) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "matching")
        existing = legacy_result("scb/java/Clone0", "matching", "No")
        existing["prompt"] = {"messages": ["not-an-object"]}
        prepared = prepare_batch([prompt], [], MODEL, "original")
        failed_response = {
            "custom_id": "request-a",
            "error": {"code": "server_error", "message": "retry later"},
            "response": None,
        }

        with tempfile.TemporaryDirectory() as root:
            destination = (
                Path(root)
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            summary = merge_batch_output(
                prepared.manifest,
                [failed_response],
                [existing],
                destination,
                [prompt],
                MODEL,
            )

        self.assertEqual(summary.reused, 0)
        self.assertEqual(summary.unwritten, 1)
        self.assertEqual(summary.response_errors, 1)
        self.assertEqual(summary.existing_result_errors, 1)


class BatchCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter_temporary = tempfile.TemporaryDirectory()
        self.adapter_dir = Path(self.adapter_temporary.name) / "adapters/closed/gpt-5_6_sol"
        self.output_root = Path(self.adapter_temporary.name) / "experiment/output/inference/gpt-5_6_sol"
        self.additional_output_root = (
            Path(self.adapter_temporary.name)
            / "experiment/output/additional/inference/gpt-5_6_sol"
        )
        self.rename_output_root = (
            Path(self.adapter_temporary.name) / "experiment/output/rename"
        )
        self.adapter_patch = mock.patch.object(
            batch_cli,
            "ADAPTER_DIR",
            self.adapter_dir,
        )
        self.adapter_patch.start()
        self.output_patch = mock.patch.object(
            batch_cli,
            "MODEL_OUTPUT_ROOT",
            self.output_root,
        )
        self.output_patch.start()
        self.additional_output_patch = mock.patch.object(
            batch_cli,
            "ADDITIONAL_MODEL_OUTPUT_ROOT",
            self.additional_output_root,
            create=True,
        )
        self.additional_output_patch.start()
        self.rename_output_patch = mock.patch.object(
            batch_cli,
            "RENAME_OUTPUT_ROOT",
            self.rename_output_root,
            create=True,
        )
        self.rename_output_patch.start()
        self.environment_patch = mock.patch.dict(os.environ, {"OPENAI_MODEL": MODEL})
        self.environment_patch.start()

    def tearDown(self) -> None:
        self.environment_patch.stop()
        self.rename_output_patch.stop()
        self.additional_output_patch.stop()
        self.output_patch.stop()
        self.adapter_patch.stop()
        self.adapter_temporary.cleanup()

    def test_prepare_binds_additional_destination_root(self) -> None:
        prompt = additional_prompt(
            "request-a",
            "scb/java/Clone0",
            "evaluate",
        )
        prompts_path = Path(self.adapter_temporary.name) / "prompts.jsonl"
        destination = self.additional_output_root / (
            "name_only/scb/java/type4_clone_definition_prompt.jsonl"
        )
        work_dir = self.adapter_dir / ".batch/additional-name-only-scb-java"
        prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "name_only",
                        "--work-dir",
                        str(work_dir),
                    ]
                )
        except ValueError as exc:
            self.fail(f"valid additional destination was rejected: {exc}")

        prepared_scope = json.loads(
            (work_dir / "prepared.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (work_dir / "manifest.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(result, 0)
        self.assertEqual(
            prepared_scope["output_root"],
            str(self.additional_output_root.resolve()),
        )
        self.assertEqual(
            manifest["destination_binding"]["output_root"],
            str(self.additional_output_root.resolve()),
        )


    def test_prepare_binds_method_naming_to_rename_output_root(self) -> None:
        prompt = method_naming_prompt()
        prompts_path = Path(self.adapter_temporary.name) / "method-naming-prompts.jsonl"
        destination = self.rename_output_root / (
            "scb/java/method_naming/good_name.jsonl"
        )
        old_destination = self.output_root / (
            "method_naming/scb/java/mask/good_name.jsonl"
        )
        work_dir = self.adapter_dir / ".batch/method-naming-scb-java-mask"
        prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

        with contextlib.redirect_stdout(io.StringIO()):
            result = batch_main(
                [
                    "prepare",
                    "--prompts",
                    str(prompts_path),
                    "--destination",
                    str(destination),
                    "--condition",
                    "mask",
                    "--work-dir",
                    str(work_dir),
                ]
            )

        prepared_scope = json.loads(
            (work_dir / "prepared.json").read_text(encoding="utf-8")
        )
        manifest = json.loads(
            (work_dir / "manifest.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(result, 0)
        self.assertEqual(
            prepared_scope["output_root"], str(self.rename_output_root.resolve())
        )
        self.assertEqual(
            prepared_scope["path"], "scb/java/method_naming/good_name.jsonl"
        )
        self.assertEqual(
            manifest["destination_binding"]["output_root"],
            str(self.rename_output_root.resolve()),
        )

        with self.assertRaisesRegex(ValueError, "destination"):
            batch_main(
                [
                    "prepare", "--prompts", str(prompts_path),
                    "--destination", str(old_destination), "--condition", "mask",
                    "--work-dir", str(work_dir),
                ]
            )

    def test_submit_accepts_additional_prepared_scope(self) -> None:
        prompt = additional_prompt(
            "request-a",
            "scb/java/Clone0",
            "evaluate",
        )
        prompts_path = Path(self.adapter_temporary.name) / "prompts.jsonl"
        destination = self.additional_output_root / (
            "name_only/scb/java/type4_clone_definition_prompt.jsonl"
        )
        work_dir = self.adapter_dir / ".batch/additional-name-only-scb-java"
        prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            batch_main(
                [
                    "prepare",
                    "--prompts",
                    str(prompts_path),
                    "--destination",
                    str(destination),
                    "--condition",
                    "name_only",
                    "--work-dir",
                    str(work_dir),
                ]
            )
        client = FakeOpenAI()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = batch_main(
                    [
                        "submit",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
        except ValueError as exc:
            self.fail(f"valid additional prepared scope was rejected: {exc}")
        self.assertEqual(result, 0)
    def test_prepare_rejects_non_batch_work_directory(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            adapter_dir = Path(root) / "adapters/closed/gpt-5_6_sol"
            prompts_path = Path(root) / "prompts.jsonl"
            destination = Path(root) / "experiment/output/inference/gpt-5_6_sol" / (
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = adapter_dir / "work"
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            work_dir.mkdir(parents=True)
            (work_dir / "input.jsonl").write_text("", encoding="utf-8")
            (work_dir / "manifest.jsonl").write_text("", encoding="utf-8")

            with mock.patch.object(batch_cli, "ADAPTER_DIR", adapter_dir), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with self.assertRaisesRegex(ValueError, r"\.batch"):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(work_dir),
                        ]
                    )

    def test_prepare_uses_openai_model_environment_variable(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        prompts_path = Path(self.adapter_temporary.name) / "prompts.jsonl"
        destination = self.output_root / "scb/java/original/type4_clone_definition_prompt.jsonl"
        work_dir = self.adapter_dir / ".batch/batch-work"
        prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "test-gpt-model"}):
            with contextlib.redirect_stdout(io.StringIO()):
                result = batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "original",
                        "--work-dir",
                        str(work_dir),
                    ]
                )

        request = json.loads(
            (work_dir / "input.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(result, 0)
        self.assertEqual(request["body"]["model"], "test-gpt-model")


    def test_openai_model_environment_variable_is_required(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_MODEL"):
                batch_cli._model_id()
    def test_merge_rejects_non_batch_work_directory(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "reuse")
        with tempfile.TemporaryDirectory() as root:
            adapter_dir = Path(root) / "adapters/closed/gpt-5_6_sol"
            prompts_path = Path(root) / "prompts.jsonl"
            destination = Path(root) / "experiment/output/inference/gpt-5_6_sol" / (
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = adapter_dir / "work"
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            work_dir.mkdir(parents=True)
            (work_dir / "input.jsonl").write_text("", encoding="utf-8")
            (work_dir / "manifest.jsonl").write_text("", encoding="utf-8")

            with mock.patch.object(batch_cli, "ADAPTER_DIR", adapter_dir), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with self.assertRaisesRegex(ValueError, r"\.batch"):
                    batch_main(
                        [
                            "merge",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(destination),
                            "--work-dir",
                            str(work_dir),
                        ]
                    )

    def test_submit_rejects_prepared_work_copied_within_batch_tree(self) -> None:
        client = FakeOpenAI()
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            adapter_dir = Path(root) / "adapters/closed/gpt-5_6_sol"
            prompts_path = Path(root) / "prompts.jsonl"
            destination = Path(root) / "experiment/output/inference/gpt-5_6_sol" / (
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            original_work = adapter_dir / ".batch/original"
            moved_work = adapter_dir / ".batch/moved"
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

            with mock.patch.object(batch_cli, "ADAPTER_DIR", adapter_dir), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(original_work),
                        ]
                    )
                shutil.copytree(original_work, moved_work)

                with self.assertRaisesRegex(ValueError, "work directory"):
                    batch_main(
                        ["submit", "--work-dir", str(moved_work)],
                        client=client,
                    )

        self.assertEqual(client.calls, [])

    def test_prepare_binds_central_gpt_destination_and_rejects_model_substitution(
        self,
    ) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            gpt_adapter = root_path / "adapters/closed/gpt-5_6_sol"
            prompts_path = root_path / "prompts.jsonl"
            work_dir = gpt_adapter / ".batch/work"
            expected_suffix = Path(
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            gpt_destination = root_path / "experiment/output/inference/gpt-5_6_sol" / expected_suffix
            other_destination = root_path / "experiment/output/inference/gemma4" / expected_suffix
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

            with mock.patch.object(batch_cli, "ADAPTER_DIR", gpt_adapter), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(gpt_destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(work_dir),
                        ]
                    )
                manifest = json.loads(
                    (work_dir / "manifest.jsonl").read_text(encoding="utf-8")
                )

                with self.assertRaisesRegex(ValueError, "destination"):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(other_destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(work_dir),
                        ]
                    )

        self.assertEqual(
            manifest["destination_binding"],
            {
                "adapter": "closed/gpt-5_6_sol",
                "adapter_dir": str(gpt_adapter.resolve()),
                "destination": str(gpt_destination.resolve()),
                "model": MODEL,
                "output_root": str((root_path / "experiment/output/inference/gpt-5_6_sol").resolve()),
                "path": expected_suffix.as_posix(),
                "work_dir": str(work_dir.resolve()),
            },
        )

    def test_prepare_rejects_batch_work_directory_under_other_adapter(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            gpt_adapter = root_path / "adapters/closed/gpt-5_6_sol"
            other_adapter = root_path / "adapters/oss/gemma4"
            prompts_path = root_path / "prompts.jsonl"
            work_dir = other_adapter / ".batch/work"
            destination = other_adapter / (
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

            with mock.patch.object(batch_cli, "ADAPTER_DIR", gpt_adapter), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with self.assertRaisesRegex(ValueError, "work directory.*adapter"):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(work_dir),
                        ]
                    )

    def test_merge_rejects_same_suffix_under_other_model_root(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "reuse")
        old = legacy_result("scb/java/Clone0", "reuse", "No")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            gpt_adapter = root_path / "adapters/closed/gpt-5_6_sol"
            prompts_path = root_path / "prompts.jsonl"
            work_dir = gpt_adapter / ".batch/work"
            suffix = Path(
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            gpt_destination = root_path / "experiment/output/inference/gpt-5_6_sol" / suffix
            other_destination = root_path / "experiment/output/inference/qwen3_6" / suffix
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            gpt_destination.parent.mkdir(parents=True)
            gpt_destination.write_text(json.dumps(old) + "\n", encoding="utf-8")
            other_destination.parent.mkdir(parents=True)
            other_destination.write_text(json.dumps(old) + "\n", encoding="utf-8")

            with mock.patch.object(batch_cli, "ADAPTER_DIR", gpt_adapter), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(gpt_destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(work_dir),
                        ]
                    )
                with self.assertRaisesRegex(ValueError, "destination"):
                    batch_main(
                        [
                            "merge",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(other_destination),
                            "--work-dir",
                            str(work_dir),
                        ]
                    )

    def test_submit_rejects_prepared_manifest_for_other_adapter_identity(self) -> None:
        client = FakeOpenAI()
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            gpt_adapter = root_path / "adapters/closed/gpt-5_6_sol"
            prompts_path = root_path / "prompts.jsonl"
            work_dir = gpt_adapter / ".batch/work"
            destination = root_path / "experiment/output/inference/gpt-5_6_sol" / (
                "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            with mock.patch.object(batch_cli, "ADAPTER_DIR", gpt_adapter), mock.patch.object(
                batch_cli,
                "MODEL_OUTPUT_ROOT",
                Path(root) / "experiment/output/inference/gpt-5_6_sol",
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(work_dir),
                        ]
                    )
                manifest_path = work_dir / "manifest.jsonl"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["destination_binding"]["adapter"] = "oss/gemma4"
                manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "adapter"):
                    batch_main(
                        ["submit", "--work-dir", str(work_dir)],
                        client=client,
                    )

        self.assertEqual(client.calls, [])

    def test_manifest_scope_change_invalidates_stale_batch_downloads(self) -> None:
        old_prompt = clone_prompt("request-a", "scb/java/Clone0", "same")
        new_prompt = clone_prompt("request-a", "scb/java/Clone1", "same")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = self.adapter_dir / ".batch/batch-work"
            command = [
                "prepare",
                "--prompts",
                str(prompts_path),
                "--destination",
                str(destination),
                "--condition",
                "original",
                "--work-dir",
                str(work_dir),
            ]
            prompts_path.write_text(json.dumps(old_prompt) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(command)
            old_input = (work_dir / "input.jsonl").read_bytes()
            for name in ("batch.json", "output.jsonl", "error.jsonl"):
                (work_dir / name).write_text("stale\n", encoding="utf-8")

            prompts_path.write_text(json.dumps(new_prompt) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(command)

            remaining = [
                name
                for name in ("batch.json", "output.jsonl", "error.jsonl")
                if (work_dir / name).exists()
            ]
            new_input = (work_dir / "input.jsonl").read_bytes()

        self.assertEqual(old_input, new_input)
        self.assertEqual(remaining, [])

    def test_changed_prepare_invalidates_stale_batch_downloads(self) -> None:
        old_prompt = clone_prompt("request-a", "scb/java/Clone0", "old")
        new_prompt = clone_prompt("request-a", "scb/java/Clone0", "new")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = self.adapter_dir / ".batch/batch-work"
            command = [
                "prepare",
                "--prompts",
                str(prompts_path),
                "--destination",
                str(destination),
                "--condition",
                "original",
                "--work-dir",
                str(work_dir),
            ]
            prompts_path.write_text(json.dumps(old_prompt) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(command)
            for name in ("batch.json", "output.jsonl", "error.jsonl"):
                (work_dir / name).write_text("stale\n", encoding="utf-8")

            prompts_path.write_text(json.dumps(new_prompt) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(command)

            remaining = [
                name
                for name in ("batch.json", "output.jsonl", "error.jsonl")
                if (work_dir / name).exists()
            ]

        self.assertEqual(remaining, [])


    def test_prepare_rejects_model_override(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            prompts_path.write_text(
                json.dumps(
                    clone_prompt("request-a", "scb/java/Clone0", "evaluate")
                )
                + "\n",
                encoding="utf-8",
            )
            destination = (
                root_path
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    batch_main(
                        [
                            "prepare",
                            "--prompts",
                            str(prompts_path),
                            "--destination",
                            str(destination),
                            "--condition",
                            "original",
                            "--work-dir",
                            str(root_path / "work"),
                            "--model",
                            "different-model",
                        ]
                    )

    def test_submit_rejects_input_that_does_not_match_manifest(self) -> None:
        client = FakeOpenAI()
        prompt = clone_prompt("request-a", "scb/java/Clone0", "manifest prompt")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "original",
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            request = json.loads(
                (work_dir / "input.jsonl").read_text(encoding="utf-8")
            )
            request["body"]["input"] = [
                {"role": "user", "content": "edited request"}
            ]
            (work_dir / "input.jsonl").write_text(
                json.dumps(request) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "manifest"):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )

        self.assertEqual(client.calls, [])

    def test_prepare_validates_destination_when_all_rows_reused(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "reuse")
        old = legacy_result("scb/java/Clone0", "reuse", "No")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = self.output_root / "scb/java/original/wrong.jsonl"
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            destination.parent.mkdir(parents=True)
            destination.write_text(json.dumps(old) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "destination"):
                batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "original",
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            self.assertFalse(work_dir.exists())

    def test_prepare_validates_destination_for_reused_and_pending_rows(self) -> None:
        reused = clone_prompt("request-a", "scb/java/Clone0", "reuse")
        pending = clone_prompt("request-b", "bcb/java/Clone1", "pending")
        pending["metadata"] = {
            **pending["metadata"],
            "dataset": "bcb",
        }
        old = legacy_result("scb/java/Clone0", "reuse", "No")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "bcb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path.write_text(
                json.dumps(reused) + "\n" + json.dumps(pending) + "\n",
                encoding="utf-8",
            )
            destination.parent.mkdir(parents=True)
            destination.write_text(json.dumps(old) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "destination"):
                batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "original",
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            self.assertFalse(work_dir.exists())

    def test_merge_all_reused_rows_without_download_files(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "reuse")
        old = legacy_result("scb/java/Clone0", "reuse", "No")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            destination.parent.mkdir(parents=True)
            destination.write_text(json.dumps(old) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "original",
                        "--work-dir",
                        str(work_dir),
                    ]
                )
                exit_code = batch_main(
                    [
                        "merge",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            rows = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], "No")

    def test_merge_pending_requires_batch_state_without_artifacts(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            prepared = prepare_batch([prompt], [], MODEL, "original")
            write_cli_prepared(prepared, work_dir)

            with self.assertRaisesRegex(FileNotFoundError, "batch.json"):
                batch_main(
                    [
                        "merge",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            self.assertFalse(destination.exists())

    def test_submit_only_uploads_input_and_creates_responses_batch(self) -> None:
        client = FakeOpenAI()
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            input_payload = (work_dir / "input.jsonl").read_bytes()
            manifest_payload = (work_dir / "manifest.jsonl").read_bytes()

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            state = json.loads(
                (work_dir / "batch.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            client.calls,
            [
                ("files.create", input_payload, "batch"),
                (
                    "batches.create",
                    "file-input",
                    "/v1/responses",
                    "24h",
                ),
            ],
        )
        self.assertEqual(state["id"], "batch-123")
        self.assertEqual(state["status"], "validating")
        self.assertEqual(state["endpoint"], "/v1/responses")
        self.assertEqual(
            state["prepared_input_sha256"], hashlib.sha256(input_payload).hexdigest()
        )
        self.assertEqual(
            state["prepared_manifest_sha256"],
            hashlib.sha256(manifest_payload).hexdigest(),
        )

    def test_status_is_read_only(self) -> None:
        client = FakeOpenAI()
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            before = {
                path.name: path.read_bytes() for path in work_dir.iterdir()
            }
            client.calls.clear()

            with contextlib.redirect_stdout(output):
                exit_code = batch_main(
                    [
                        "status",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
            after = {path.name: path.read_bytes() for path in work_dir.iterdir()}

        self.assertEqual(exit_code, 0)
        self.assertEqual(client.calls, [("batches.retrieve", "batch-123")])
        self.assertEqual(json.loads(output.getvalue())["status"], "completed")
        self.assertEqual(before, after)

    def test_status_rejects_retrieved_input_file_mismatch(self) -> None:
        client = FakeOpenAI()
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            client.calls.clear()
            client.batches.retrieved_input_file_id = "file-other"

            with self.assertRaisesRegex(ValueError, "input_file_id"):
                batch_main(
                    [
                        "status",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )

        self.assertEqual(client.calls, [("batches.retrieve", "batch-123")])

    def test_status_rejects_changed_prepared_manifest_before_api(self) -> None:
        client = FakeOpenAI()
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            manifest_path = work_dir / "manifest.jsonl"
            manifest_path.write_bytes(manifest_path.read_bytes() + b" ")
            client.calls.clear()

            with self.assertRaisesRegex(ValueError, "prepared files"):
                batch_main(
                    [
                        "status",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )

        self.assertEqual(client.calls, [])

    def test_download_rejects_batch_id_not_saved_for_work_dir(self) -> None:
        client = FakeOpenAI()
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            client.calls.clear()

            with self.assertRaisesRegex(ValueError, "saved Batch id"):
                batch_main(
                    [
                        "download",
                        "--batch-id",
                        "batch-other",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )

        self.assertEqual(client.calls, [])

    def test_download_writes_output_and_error_files(self) -> None:
        client = FakeOpenAI()
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            client.calls.clear()

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = batch_main(
                    [
                        "download",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
            output = (work_dir / "output.jsonl").read_bytes()
            errors = (work_dir / "error.jsonl").read_bytes()
            state = json.loads(
                (work_dir / "batch.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(output, client.files.downloads["file-output"])
        self.assertEqual(errors, client.files.downloads["file-error"])
        self.assertEqual(
            state["downloaded_artifacts"],
            {
                "output.jsonl": {
                    "present": True,
                    "file_id": "file-output",
                    "sha256": hashlib.sha256(output).hexdigest(),
                },
                "error.jsonl": {
                    "present": True,
                    "file_id": "file-error",
                    "sha256": hashlib.sha256(errors).hexdigest(),
                },
            },
        )

        self.assertEqual(
            client.calls,
            [
                ("batches.retrieve", "batch-123"),
                ("files.content", "file-output"),
                ("files.content", "file-error"),
            ],
        )

    def test_download_records_absent_error_artifact_and_removes_stale_file(self) -> None:
        client = FakeOpenAI()
        client.batches.retrieved_error_file_id = None
        with tempfile.TemporaryDirectory() as root:
            work_dir = self.adapter_dir / ".batch/work"
            prepared = prepare_batch(
                [clone_prompt("request-a", "scb/java/Clone0", "evaluate")],
                [],
                MODEL,
                "original",
            )
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            (work_dir / "error.jsonl").write_text("stale\n", encoding="utf-8")
            client.calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = batch_main(
                    [
                        "download",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
            state = json.loads(
                (work_dir / "batch.json").read_text(encoding="utf-8")
            )
            error_exists = (work_dir / "error.jsonl").exists()
            output_exists = (work_dir / "output.jsonl").is_file()

        self.assertEqual(exit_code, 0)
        self.assertTrue(output_exists)
        self.assertFalse(error_exists)
        self.assertEqual(
            state["downloaded_artifacts"]["error.jsonl"],
            {
                "present": False,
                "file_id": None,
                "sha256": None,
            },
        )

    def test_merge_rejects_replaced_download_artifact(self) -> None:
        client = FakeOpenAI()
        client.files.downloads["file-error"] = b""
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            prepared = prepare_batch([prompt], [], MODEL, "original")
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
                batch_main(
                    [
                        "download",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
            (work_dir / "output.jsonl").write_text(
                json.dumps(batch_response("request-a", "Yes")) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "artifact.*sha256"):
                batch_main(
                    [
                        "merge",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            self.assertFalse(destination.exists())

    def test_merge_rejects_deleted_recorded_present_download_artifacts(self) -> None:
        client = FakeOpenAI()
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            prepared = prepare_batch([prompt], [], MODEL, "original")
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(["submit", "--work-dir", str(work_dir)], client=client)
                batch_main(
                    [
                        "download",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
            (work_dir / "output.jsonl").unlink()
            (work_dir / "error.jsonl").unlink()

            with self.assertRaisesRegex(ValueError, "artifact.*presence"):
                batch_main(
                    [
                        "merge",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--work-dir",
                        str(work_dir),
                    ]
                )

            self.assertFalse(destination.exists())

    def test_merge_rejects_download_with_wrong_saved_endpoint(self) -> None:
        client = FakeOpenAI()
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            prompts_path.write_text(json.dumps(prompt) + "\n", encoding="utf-8")
            prepared = prepare_batch([prompt], [], MODEL, "original")
            write_cli_prepared(prepared, work_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            state = json.loads(
                (work_dir / "batch.json").read_text(encoding="utf-8")
            )
            state["endpoint"] = "/v1/embeddings"
            (work_dir / "batch.json").write_text(
                json.dumps(state) + "\n",
                encoding="utf-8",
            )
            (work_dir / "output.jsonl").write_text(
                json.dumps(batch_response("request-a", "Yes")) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "saved Batch endpoint"):
                batch_main(
                    [
                        "merge",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--work-dir",
                        str(work_dir),
                    ]
                )

    def test_prepare_and_merge_are_offline_explicit_commands(self) -> None:
        prompt = clone_prompt("request-a", "scb/java/Clone0", "evaluate")
        client = FakeOpenAI()
        client.files.downloads["file-output"] = (
            json.dumps(batch_response("request-a", "Yes")) + "\n"
        ).encode("utf-8")
        client.files.downloads["file-error"] = b""
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            destination = (
                self.output_root
                / "scb/java/original/type4_clone_definition_prompt.jsonl"
            )
            work_dir = self.adapter_dir / ".batch/batch-work"
            prompts_path.write_text(
                json.dumps(prompt, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )

            with contextlib.redirect_stdout(io.StringIO()):
                prepare_exit = batch_main(
                    [
                        "prepare",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--condition",
                        "original",
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    ["submit", "--work-dir", str(work_dir)],
                    client=client,
                )
            with contextlib.redirect_stdout(io.StringIO()):
                batch_main(
                    [
                        "download",
                        "--batch-id",
                        "batch-123",
                        "--work-dir",
                        str(work_dir),
                    ],
                    client=client,
                )
            with contextlib.redirect_stdout(io.StringIO()):
                merge_exit = batch_main(
                    [
                        "merge",
                        "--prompts",
                        str(prompts_path),
                        "--destination",
                        str(destination),
                        "--work-dir",
                        str(work_dir),
                    ]
                )
            rows = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(prepare_exit, 0)
        self.assertEqual(merge_exit, 0)
        self.assertEqual(rows[0]["text"], "Yes")
        self.assertEqual(
            rows[0]["metadata"]["dataset_metadata"]["id"],
            "scb/java/Clone0",
        )


if __name__ == "__main__":
    unittest.main()
