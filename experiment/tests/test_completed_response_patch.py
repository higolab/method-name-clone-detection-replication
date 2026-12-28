from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from inference.adapters.runtime.results import legacy_result_payload
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from lib.data import read_jsonl, write_jsonl
from rename.good_name.patch_results import apply_completed_response_patches
from rename.good_name.results import canonical_good_name_result


MODEL = "gpt-5.6-sol"
MODEL_PATH = "openai:responses"


def prompt(experiment_id: str, custom_id: str) -> dict[str, object]:
    return {
        "id": custom_id,
        "task": "method_naming",
        "input": [{"role": "user", "content": f"name {experiment_id}"}],
        "metadata": {
            "id": experiment_id,
            "dataset": "scb",
            "language": "cs",
            "condition": "mask",
            "masked_name": "method_0",
            "source_method_index": 0,
            "source_pair_id": experiment_id.rsplit("::", 1)[0],
        },
    }


def existing_result(item: dict[str, object], text: str) -> dict[str, object]:
    result = InferenceResult(
        text=text,
        model_name=MODEL,
        model_path=MODEL_PATH,
        prompt=Prompt.from_dict({"messages": item["input"]}),
        generation_config=GenerationConfig(
            max_new_tokens=16, temperature=0.0, top_p=1.0, top_k=1
        ),
        metadata={"provider": "openai", "reasoning_effort": "none"},
    )
    return legacy_result_payload(result, item)


class CompletedResponsePatchTest(unittest.TestCase):
    def test_patch_inserts_resolved_result_in_prompt_order_and_removes_error(self) -> None:
        first = prompt("scb/cs/Clone0::0", "request-0")
        second = prompt("scb/cs/Clone0::1", "request-1")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            results_path = root_path / "good_name.jsonl"
            errors_path = root_path / "good_name.errors.jsonl"
            patches_path = root_path / "completed_response_patches.jsonl"
            write_jsonl(prompts_path, [first, second])
            write_jsonl(results_path, [existing_result(second, "SecondName")])
            write_jsonl(errors_path, [{
                "experiment_id": "scb/cs/Clone0::0",
                "custom_id": "request-0",
                "error_category": "invalid_batch_response",
            }])
            write_jsonl(patches_path, [{
                "schema_version": "1.0",
                "experiment_id": "scb/cs/Clone0::0",
                "custom_id": "request-0",
                "text": "FirstName",
                "model_name": MODEL,
                "model_path": MODEL_PATH,
                "generation_config": {
                    "max_new_tokens": 32,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                },
                "provenance": {
                    "operation": "import_user_supplied_completed_response",
                    "confirmed_same_model": True,
                    "confirmed_same_prompt": True,
                    "response_envelope_available": False,
                },
            }])

            summary = apply_completed_response_patches(
                prompts_path, results_path, errors_path, patches_path
            )
            rows = tuple(read_jsonl(results_path))
            errors = tuple(read_jsonl(errors_path))

        self.assertEqual(summary.patched, 1)
        self.assertEqual(summary.remaining_errors, 0)
        self.assertEqual([row["text"] for row in rows], ["FirstName", "SecondName"])
        self.assertEqual(rows[0]["generation_config"]["max_new_tokens"], 32)
        self.assertEqual(
            rows[0]["metadata"]["patch_provenance"]["operation"],
            "import_user_supplied_completed_response",
        )
        self.assertEqual(errors, ())
        normalized = canonical_good_name_result(
            rows[0], first, MODEL, MODEL_PATH
        )
        self.assertEqual(normalized["text"], "FirstName")

    def test_patch_rejects_id_without_matching_error_before_writing(self) -> None:
        item = prompt("scb/cs/Clone0::0", "request-0")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            prompts_path = root_path / "prompts.jsonl"
            results_path = root_path / "good_name.jsonl"
            errors_path = root_path / "good_name.errors.jsonl"
            patches_path = root_path / "completed_response_patches.jsonl"
            write_jsonl(prompts_path, [item])
            write_jsonl(results_path, [])
            write_jsonl(errors_path, [])
            patch = {
                "schema_version": "1.0",
                "experiment_id": "scb/cs/Clone0::0",
                "custom_id": "request-0",
                "text": "FirstName",
                "model_name": MODEL,
                "model_path": MODEL_PATH,
                "generation_config": {
                    "max_new_tokens": 32, "temperature": 0.0, "top_p": 1.0, "top_k": 1
                },
                "provenance": {
                    "operation": "import_user_supplied_completed_response",
                    "confirmed_same_model": True,
                    "confirmed_same_prompt": True,
                    "response_envelope_available": False,
                },
            }
            write_jsonl(patches_path, [patch])
            old_results = results_path.read_bytes()
            old_errors = errors_path.read_bytes()

            with self.assertRaisesRegex(ValueError, "has no matching error"):
                apply_completed_response_patches(
                    prompts_path, results_path, errors_path, patches_path
                )

            self.assertEqual(results_path.read_bytes(), old_results)
            self.assertEqual(errors_path.read_bytes(), old_errors)


if __name__ == "__main__":
    unittest.main()
