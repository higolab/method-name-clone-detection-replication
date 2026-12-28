from __future__ import annotations

import unittest

from inference.adapters.runtime.results import (
    canonical_experiment_id,
    index_existing_results,
    legacy_result_payload,
    select_pending_prompts,
    valid_result,
)
from inference.adapters.runtime.config import LLM_GENERATION_CONFIG
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from lib.data import PromptRecord


class LegacyInferenceResultsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.prompt = PromptRecord(
            id="prompt-0",
            task="clone_detection",
            prompt_variant="fixture",
            input=[{"role": "user", "content": "Are these clones?"}],
            metadata={
                "pair_id": "scb/java/Clone0",
                "id": "scb/java/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "original",
            },
            provenance={"upstream_manifest_hash": "abc"},
        ).to_dict()
        self.result = InferenceResult(
            text="No",
            model_name="fixture-model",
            model_path="fixture/path",
            prompt=Prompt.from_dict({"messages": self.prompt["input"]}),
            generation_config=GenerationConfig(),
            metadata={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        )
        self.old_result = {
            "text": "No",
            "model_name": "fixture-model",
            "model_path": "fixture/path",
            "prompt": {"messages": self.prompt["input"]},
            "generation_config": LLM_GENERATION_CONFIG.to_dict(),
            "metadata": {
                "dataset_metadata": {
                    "id": "scb/java/original/Clone0",
                    "dataset": "scb",
                    "language": "java",
                    "condition": "original",
                },
            },
        }

    def test_legacy_payload_has_historical_shape(self) -> None:
        payload = legacy_result_payload(self.result, self.prompt)

        self.assertEqual(
            list(payload),
            ["text", "model_name", "model_path", "prompt", "generation_config", "metadata"],
        )
        self.assertEqual(payload["metadata"]["dataset_metadata"], self.prompt["metadata"])
        self.assertEqual(payload["metadata"]["dataset_metadata"]["id"], "scb/java/Clone0")

    def test_current_and_saved_ids_share_canonical_identity(self) -> None:
        current = {
            "metadata": {
                "id": "scb/java/original/Clone0",
                "pair_id": "scb/java/original/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "original",
            }
        }
        self.assertEqual(
            canonical_experiment_id(current, "original"),
            "scb/java/Clone0",
        )
        self.assertEqual(
            canonical_experiment_id(self.old_result, "original"),
            "scb/java/Clone0",
        )

    def test_pair_id_only_legacy_result_keeps_explicit_read_compatibility(self) -> None:
        legacy = {
            **self.old_result,
            "metadata": {
                "dataset_metadata": {
                    "pair_id": "scb/java/original/Clone0",
                    "dataset": "scb",
                    "language": "java",
                    "condition": "original",
                }
            },
        }

        self.assertEqual(
            canonical_experiment_id(legacy, "original"),
            "scb/java/Clone0",
        )

    def test_flat_pair_id_legacy_result_is_reused_and_normalized(self) -> None:
        legacy = {
            **self.old_result,
            "metadata": {
                "pair_id": "scb/java/original/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "original",
                "input_tokens": 4,
            },
        }

        selection = select_pending_prompts(
            [self.prompt],
            index_existing_results([legacy], "original"),
            "original",
            "clone_detection",
            "fixture-model",
            "fixture/path",
        )

        self.assertEqual(len(selection.reused), 1)
        normalized = selection.reused[0]["metadata"]
        self.assertEqual(normalized["input_tokens"], 4)
        self.assertEqual(normalized["dataset_metadata"], self.prompt["metadata"])

    def test_success_payload_removes_execution_timing_at_every_metadata_depth(self) -> None:
        result = InferenceResult(
            text=self.result.text,
            model_name=self.result.model_name,
            model_path=self.result.model_path,
            prompt=self.result.prompt,
            generation_config=self.result.generation_config,
            metadata={
                "load_seconds": 1.0,
                "tp_fallback_seconds": 2.0,
                "gemma_oom_recovery": {
                    "load_attempts": [{"load_seconds": 3.0, "backend": "offload"}],
                },
            },
        )

        payload = legacy_result_payload(result, self.prompt)

        metadata = payload["metadata"]
        self.assertNotIn("load_seconds", metadata)
        self.assertNotIn("tp_fallback_seconds", metadata)
        self.assertEqual(
            metadata["gemma_oom_recovery"]["load_attempts"],
            [{"backend": "offload"}],
        )

    def test_mismatched_current_and_legacy_ids_are_rejected(self) -> None:
        inconsistent = {
            "metadata": {
                "id": "scb/java/Clone0",
                "pair_id": "scb/java/Clone1",
                "dataset": "scb",
                "language": "java",
            }
        }

        with self.assertRaisesRegex(ValueError, "id and pair_id do not match"):
            canonical_experiment_id(inconsistent, "original")

    def test_relative_path_must_match_experiment_id(self) -> None:
        inconsistent = {
            "metadata": {
                "id": "scb/java/Clone0",
                "pair_id": "scb/java/Clone0",
                "relative_path": "Clone1",
                "dataset": "scb",
                "language": "java",
                "condition": "original",
            }
        }

        with self.assertRaisesRegex(ValueError, "relative_path does not match"):
            canonical_experiment_id(inconsistent, "original")

    def test_qualified_id_must_match_declared_dataset_and_language(self) -> None:
        inconsistent = {
            "metadata": {
                "id": "other/py/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "original",
            }
        }

        with self.assertRaisesRegex(ValueError, "dataset or language"):
            canonical_experiment_id(inconsistent, "original")

    def test_experiment_id_must_be_normalized(self) -> None:
        inconsistent = {
            "metadata": {
                "id": "scb/java/group//Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "original",
            }
        }

        with self.assertRaisesRegex(ValueError, "normalized"):
            canonical_experiment_id(inconsistent, "original")

    def test_same_id_and_prompt_is_reused_but_changed_prompt_is_pending(self) -> None:
        existing = index_existing_results([self.old_result], "original")
        same = select_pending_prompts(
            [self.prompt], existing, "original", "clone_detection", "fixture-model", "fixture/path"
        )
        changed = {**self.prompt, "input": [{"role": "user", "content": "changed"}]}
        different = select_pending_prompts(
            [changed], existing, "original", "clone_detection", "fixture-model", "fixture/path"
        )

        self.assertEqual(len(same.reused), 1)
        self.assertEqual(len(same.pending), 0)
        self.assertEqual(len(different.pending), 1)
        self.assertEqual(different.prompt_mismatches, ("scb/java/Clone0",))

    def test_invalid_task_result_is_rejected(self) -> None:
        invalid = {**self.old_result, "text": "Maybe"}
        with self.assertRaisesRegex(ValueError, "text does not satisfy"):
            select_pending_prompts(
                [self.prompt],
                index_existing_results([invalid], "original"),
                "original",
                "clone_detection",
                "fixture-model",
                "fixture/path",
            )

    def test_method_name_validation_is_explicit_for_each_supported_language(self) -> None:
        cases = {
            "c": ("snake_case2", ("$generated", "return")),
            "cpp": ("camelCase2", ("$generated", "class")),
            "cs": ("@class", ("$generated", "class")),
            "java": ("$generated", ("@class", "class")),
            "javascript": ("$handler", ("ready?", "function")),
            "typescript": ("_parse2", ("ready?", "interface")),
            "go": ("Δelta2", ("$value", "func")),
            "ruby": ("ready?", ("$global", "def")),
            "rust": ("r#type", ("ready?", "fn")),
            "py": ("café", ("$value", "class")),
        }

        for language, (valid_name, invalid_names) in cases.items():
            with self.subTest(language=language, name=valid_name):
                self.assertTrue(
                    valid_result(
                        {
                            "text": valid_name,
                            "metadata": {
                                "dataset_metadata": {"language": language}
                            },
                        },
                        "method_naming",
                    )
                )
            for invalid_name in invalid_names:
                with self.subTest(language=language, name=invalid_name):
                    self.assertFalse(
                        valid_result(
                            {
                                "text": invalid_name,
                                "metadata": {
                                    "dataset_metadata": {"language": language}
                                },
                            },
                            "method_naming",
                        )
                    )

    def test_method_name_validation_rejects_undeclared_language(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "unsupported method-naming result language: php"
        ):
            valid_result(
                {
                    "text": "valid_name",
                    "metadata": {"dataset_metadata": {"language": "php"}},
                },
                "method_naming",
            )

    def test_incomplete_six_key_result_is_rejected(self) -> None:
        incomplete = dict(self.old_result)
        incomplete.pop("generation_config")

        with self.assertRaisesRegex(ValueError, "missing keys: generation_config"):
            select_pending_prompts(
                [self.prompt],
                index_existing_results([incomplete], "original"),
                "original",
                "clone_detection",
                "fixture-model",
                "fixture/path",
            )

    def test_result_with_extra_top_level_key_is_rejected(self) -> None:
        extended = {**self.old_result, "obsolete_extra": True}

        with self.assertRaisesRegex(ValueError, "unexpected keys: obsolete_extra"):
            select_pending_prompts(
                [self.prompt],
                index_existing_results([extended], "original"),
                "original",
                "clone_detection",
                "fixture-model",
                "fixture/path",
            )

    def test_malformed_saved_prompt_is_rejected(self) -> None:
        malformed = {**self.old_result, "prompt": {"messages": "not-a-list"}}

        with self.assertRaisesRegex(ValueError, "invalid prompt"):
            select_pending_prompts(
                [self.prompt],
                index_existing_results([malformed], "original"),
                "original",
                "clone_detection",
                "fixture-model",
                "fixture/path",
            )

    def test_duplicate_existing_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate existing result"):
            index_existing_results([self.old_result, self.old_result], "original")

    def test_existing_result_from_another_condition_is_rejected(self) -> None:
        other_condition = {
            **self.old_result,
            "metadata": {
                "dataset_metadata": {
                    **self.old_result["metadata"]["dataset_metadata"],
                    "condition": "mask",
                }
            },
        }

        with self.assertRaisesRegex(ValueError, "does not match requested condition"):
            index_existing_results([other_condition], "original")

    def test_reuse_requires_the_same_model_and_generation_config(self) -> None:
        existing = index_existing_results([self.old_result], "original")

        with self.assertRaisesRegex(ValueError, "model identity"):
            select_pending_prompts(
                [self.prompt],
                existing,
                "original",
                "clone_detection",
                "different-model",
                "fixture/path",
            )
        changed_config = {
            **self.prompt,
            "generation_config": {
                **LLM_GENERATION_CONFIG.to_dict(),
                "max_new_tokens": 32,
            },
        }
        with self.assertRaisesRegex(ValueError, "generation_config"):
            select_pending_prompts(
                [changed_config],
                existing,
                "original",
                "clone_detection",
                "fixture-model",
                "fixture/path",
            )
