from __future__ import annotations

import unittest

from inference.adapters.runtime.results import legacy_result_payload
from inference.adapters.runtime.runner import InferenceRunner
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from lib.data import PromptRecord


class AdapterContractTest(unittest.TestCase):
    def test_adapter_runner_emits_legacy_inference_record_shape(self) -> None:
        prompt = PromptRecord(
            id="prompt-2",
            task="clone_detection",
            prompt_variant="type4_clone_definition_prompt",
            input=[{"role": "user", "content": "question"}],
            metadata={"pair_id": "fixture/java/Clone0", "id": "fixture/java/Clone0"},
            provenance={"upstream_manifest_hash": "abc"},
        ).to_dict()
        result = InferenceResult(
            text="No",
            model_name="fixture-model",
            model_path="fixture",
            prompt=Prompt.from_text("question"),
            generation_config=GenerationConfig(),
            metadata={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        )

        record = legacy_result_payload(result, prompt)

        self.assertEqual(
            list(record),
            ["text", "model_name", "model_path", "prompt", "generation_config", "metadata"],
        )
        self.assertEqual(record["text"], "No")
        self.assertEqual(record["model_name"], "fixture-model")
        self.assertEqual(
            record["metadata"]["dataset_metadata"],
            {"pair_id": "fixture/java/Clone0", "id": "fixture/java/Clone0"},
        )

    def test_runner_does_not_forward_legacy_result_conversion(self) -> None:
        self.assertNotIn("result_payload", vars(InferenceRunner))


if __name__ == "__main__":
    unittest.main()
