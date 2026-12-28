from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt


def load_infer_tp():
    torch = types.ModuleType("torch")
    torch.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    torch.distributed = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
    )
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = type("AutoModelForCausalLM", (), {})
    transformers.AutoProcessor = type("AutoProcessor", (), {})
    with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
        return importlib.import_module("inference.adapters.oss.gemma4.infer_tp")


infer_tp = load_infer_tp()


class FakeTokenIds:
    def __init__(self, values: list[int]):
        self.values = values
        self.shape = (1, len(values))

    def __getitem__(self, item):
        if item == 0:
            return FakeTokenIds(self.values)
        if isinstance(item, slice):
            return FakeTokenIds(self.values[item])
        raise TypeError(item)


class FakeProcessor:
    def apply_chat_template(self, *args, **kwargs):
        return "prompt text"

    def decode(self, *args, **kwargs):
        return "Yes"

    def parse_response(self, response):
        return {"content": response}


class FakeModel:
    device = "cuda:0"
    dtype = "torch.bfloat16"
    _tp_plan = {"layers.*.self_attn.q_proj": "colwise"}
    config = type("Config", (), {"_attn_implementation": "sdpa"})()


class GemmaTensorParallelErrorTest(unittest.TestCase):
    def test_prompt_formatting_failure_has_distinct_chained_operation(self) -> None:
        class FormattingFailureProcessor(FakeProcessor):
            def apply_chat_template(self, *args, **kwargs):
                raise RuntimeError("format failed")

        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            return_value=(
                FormattingFailureProcessor(),
                FakeModel(),
                1.0,
                "newly_loaded",
            ),
        ):
            with self.assertRaises(infer_tp.GemmaTensorParallelError) as raised:
                infer_tp.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(
            details["failed_operation"], "format_tensor_parallel_prompt"
        )
        self.assertEqual(details["underlying_error_type"], "RuntimeError")
        self.assertEqual(details["underlying_error"], "format failed")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_response_decoding_failure_has_distinct_chained_operation(self) -> None:
        class DecodeFailureProcessor(FakeProcessor):
            def decode(self, *args, **kwargs):
                raise RuntimeError("decode failed")

        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            return_value=(
                DecodeFailureProcessor(),
                FakeModel(),
                1.0,
                "newly_loaded",
            ),
        ), patch.object(
            infer_tp,
            "generate_response",
            return_value=(
                {"input_ids": FakeTokenIds([1, 2])},
                FakeTokenIds([1, 2, 3]),
                2.0,
            ),
        ):
            with self.assertRaises(infer_tp.GemmaTensorParallelError) as raised:
                infer_tp.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(
            details["failed_operation"], "decode_tensor_parallel_response"
        )
        self.assertEqual(details["generation_seconds"], 2.0)
        self.assertEqual(details["underlying_error"], "decode failed")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_load_failure_records_attempt_duration(self) -> None:
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            side_effect=RuntimeError("load failed"),
        ):
            with self.assertRaises(infer_tp.GemmaTensorParallelError) as raised:
                infer_tp.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        attempt = raised.exception.error_details["gemma_oom_recovery"][
            "load_attempts"
        ][0]
        self.assertEqual(attempt["outcome"], "error")
        self.assertGreaterEqual(attempt["load_seconds"], 0.0)

    def test_success_records_requested_and_resolved_runtime(self) -> None:
        inputs = {"input_ids": FakeTokenIds([1, 2])}
        generated = FakeTokenIds([1, 2, 3])
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            return_value=(FakeProcessor(), FakeModel(), 1.0, "newly_loaded"),
        ), patch.object(
            infer_tp,
            "generate_response",
            return_value=(inputs, generated, 2.0),
        ):
            result = infer_tp.infer(
                Prompt.from_text("question"),
                GenerationConfig(max_new_tokens=16),
            )

        metadata = result.metadata
        self.assertEqual(metadata["tp_nproc_requested"], "2")
        self.assertEqual(metadata["tensor_parallel_world_size"], 2)
        self.assertEqual(metadata["resolved_local_device"], "cuda:0")
        self.assertEqual(metadata["resolved_attn_implementation"], "sdpa")
        self.assertEqual(metadata["dtype_requested"], "auto")
        self.assertEqual(
            metadata["device_placement_requested"], "transformers_tensor_parallel"
        )
        self.assertEqual(metadata["tp_plan_requested"], "auto")
        self.assertEqual(metadata["model_load_state"], "newly_loaded")
        self.assertEqual(
            metadata["gemma_oom_recovery"]["load_attempts"][0][
                "model_load_state"
            ],
            "newly_loaded",
        )
        self.assertFalse(metadata["gemma_oom_recovery"]["tp_fallback_used"])

    def test_missing_resolved_dtype_is_rejected_before_success_metadata(self) -> None:
        model = FakeModel()
        model.dtype = None
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            return_value=(FakeProcessor(), model, 1.0, "newly_loaded"),
        ), patch.object(
            infer_tp,
            "generate_response",
            return_value=(
                {"input_ids": FakeTokenIds([1, 2])},
                FakeTokenIds([1, 2, 3]),
                2.0,
            ),
        ):
            with self.assertRaises(infer_tp.GemmaTensorParallelError) as raised:
                infer_tp.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(
            details["failed_operation"],
            "collect_tensor_parallel_runtime_provenance",
        )
        self.assertIn("resolved dtype", details["underlying_error"])

    def test_failure_records_requested_runtime_and_underlying_cause(self) -> None:
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            return_value=(FakeProcessor(), FakeModel(), 1.0, "newly_loaded"),
        ), patch.object(
            infer_tp,
            "generate_response",
            side_effect=RuntimeError("generation failed"),
        ):
            with self.assertRaises(infer_tp.GemmaTensorParallelError) as raised:
                infer_tp.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(details["failed_operation"], "generate_tensor_parallel_response")
        self.assertEqual(details["dtype_requested"], "auto")
        self.assertEqual(details["tp_plan_requested"], "auto")
        self.assertEqual(details["underlying_error_type"], "RuntimeError")
        self.assertEqual(details["underlying_error"], "generation failed")
        self.assertEqual(
            details["gemma_oom_recovery"]["load_attempts"][0]["resolved_dtype"],
            "torch.bfloat16",
        )
        self.assertFalse(
            details["gemma_oom_recovery"]["load_attempts"][0]["use_cache"]
        )

    def test_runtime_provenance_failure_records_generation_duration(self) -> None:
        model = FakeModel()
        model._tp_plan = None
        inputs = {"input_ids": FakeTokenIds([1, 2])}
        generated = FakeTokenIds([1, 2, 3])
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch.object(
            infer_tp,
            "load_model",
            return_value=(FakeProcessor(), model, 1.0, "newly_loaded"),
        ), patch.object(
            infer_tp,
            "generate_response",
            return_value=(inputs, generated, 2.0),
        ):
            with self.assertRaises(infer_tp.GemmaTensorParallelError) as raised:
                infer_tp.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(
            details["failed_operation"], "collect_tensor_parallel_runtime_provenance"
        )
        self.assertEqual(details["generation_seconds"], 2.0)
        self.assertEqual(details["underlying_error_type"], "RuntimeError")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        attempt = details["gemma_oom_recovery"]["load_attempts"][0]
        self.assertEqual(attempt["outcome"], "error")
        self.assertEqual(attempt["load_seconds"], 1.0)
        self.assertIn("resolved _tp_plan", attempt["error"])

    def test_world_size_one_is_rejected(self) -> None:
        args = Namespace(attn_implementation="", disable_cache=True)
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "1", "GEMMA4_TP_NPROC": "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "WORLD_SIZE must be greater than 1"):
                infer_tp.validate_args(args)

    def test_requested_nproc_must_be_a_positive_integer(self) -> None:
        args = Namespace(attn_implementation="", disable_cache=True)
        for requested_nproc in ("", "0", "-1", "two"):
            with self.subTest(requested_nproc=requested_nproc), patch.dict(
                infer_tp.os.environ,
                {
                    "RANK": "0",
                    "WORLD_SIZE": "2",
                    "GEMMA4_TP_NPROC": requested_nproc,
                },
                clear=True,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "GEMMA4_TP_NPROC must be a positive integer",
                ):
                    infer_tp.validate_args(args)

    def test_requested_nproc_must_equal_world_size(self) -> None:
        args = Namespace(attn_implementation="", disable_cache=True)
        with patch.dict(
            infer_tp.os.environ,
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "4"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "GEMMA4_TP_NPROC must equal WORLD_SIZE",
            ):
                infer_tp.validate_args(args)

    def test_per_record_failure_is_written_to_error_sidecar(self) -> None:
        payload = {
            "id": "request-0",
            "task": "clone_detection",
            "prompt": {"messages": [{"role": "user", "content": "compare"}]},
            "metadata": {
                "id": "scb/java/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "mask",
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "output.jsonl"
            args = Namespace(input=None, jsonl=True, output=None, output_root=None)
            with patch.object(infer_tp, "parse_args", return_value=args), patch.object(
                infer_tp, "validate_args"
            ), patch.object(
                infer_tp, "resolve_output_path", return_value=output_path
            ), patch.object(
                infer_tp, "initialize_output"
            ), patch.object(
                infer_tp, "load_payloads", return_value=[(1, payload, None)]
            ), patch.object(
                infer_tp,
                "infer_from_payload",
                side_effect=RuntimeError("tp generation failed"),
            ), patch.object(
                infer_tp, "is_main_process", return_value=True
            ), patch.object(
                infer_tp, "distributed_barrier"
            ), patch.object(
                infer_tp, "destroy_process_group"
            ):
                status = infer_tp.main()

            errors = [
                json.loads(line)
                for line in (Path(temporary) / "output.errors.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(status, 1)
        self.assertEqual(errors[0]["experiment_id"], "scb/java/Clone0")
        self.assertEqual(errors[0]["record_index"], 1)
        self.assertEqual(errors[0]["operation"], "run_model_inference")
        self.assertEqual(errors[0]["error"], "tp generation failed")

    def test_file_read_failure_preserves_output_and_writes_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "missing.jsonl"
            output_path = root / "output.jsonl"
            original = "preserve canonical output\n"
            output_path.write_text(original, encoding="utf-8")
            args = Namespace(
                input=input_path,
                jsonl=True,
                output=None,
                output_root=None,
            )
            with patch.object(
                infer_tp, "parse_args", return_value=args
            ), patch.object(
                infer_tp, "validate_args"
            ), patch.object(
                infer_tp, "resolve_output_path", return_value=output_path
            ), patch.object(
                infer_tp, "is_main_process", return_value=True
            ), patch.object(
                infer_tp, "distributed_barrier"
            ), patch.object(
                infer_tp, "destroy_process_group"
            ):
                status = infer_tp.main()

            error = json.loads(
                (root / "output.errors.jsonl").read_text(encoding="utf-8")
            )
            preserved_output = output_path.read_text(encoding="utf-8")

        self.assertEqual(status, 1)
        self.assertEqual(preserved_output, original)
        self.assertEqual(error["operation"], "read_jsonl_input")
        self.assertEqual(error["error_category"], "input_read_error")
        self.assertEqual(error["error_type"], "FileNotFoundError")
        self.assertIn(str(input_path), error["error"])

    def test_per_record_failure_preserves_error_details(self) -> None:
        class DetailedInferenceError(RuntimeError):
            def __init__(self) -> None:
                super().__init__("tp generation failed")
                self.error_details = {"failed_operation": "generate_tensor_parallel_response"}

        payload = {
            "id": "request-0",
            "task": "clone_detection",
            "prompt": {"messages": [{"role": "user", "content": "compare"}]},
            "metadata": {
                "id": "scb/java/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "mask",
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "output.jsonl"
            args = Namespace(input=None, jsonl=True, output=None, output_root=None)
            with patch.object(infer_tp, "parse_args", return_value=args), patch.object(
                infer_tp, "validate_args"
            ), patch.object(
                infer_tp, "resolve_output_path", return_value=output_path
            ), patch.object(
                infer_tp, "initialize_output"
            ), patch.object(
                infer_tp, "load_payloads", return_value=[(1, payload, None)]
            ), patch.object(
                infer_tp,
                "infer_from_payload",
                side_effect=DetailedInferenceError(),
            ), patch.object(
                infer_tp, "is_main_process", return_value=True
            ), patch.object(
                infer_tp, "distributed_barrier"
            ), patch.object(
                infer_tp, "destroy_process_group"
            ):
                status = infer_tp.main()

            error = json.loads(
                (Path(temporary) / "output.errors.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )

        self.assertEqual(status, 1)
        self.assertEqual(error["error_details"], {
            "failed_operation": "generate_tensor_parallel_response"
        })

    def test_invalid_identity_is_rejected_before_tensor_parallel_inference(self) -> None:
        payload = {
            "task": "clone_detection",
            "input": [{"role": "user", "content": "compare"}],
            "metadata": {
                "id": "scb/java/Clone0",
                "relative_path": "Clone1",
                "dataset": "scb",
                "language": "java",
                "condition": "mask",
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "output.jsonl"
            args = Namespace(input=None, jsonl=True, output=None, output_root=None)
            with patch.object(infer_tp, "parse_args", return_value=args), patch.object(
                infer_tp, "validate_args"
            ), patch.object(
                infer_tp, "resolve_output_path", return_value=output_path
            ), patch.object(
                infer_tp, "initialize_output"
            ), patch.object(
                infer_tp, "load_payloads", return_value=[(1, payload, None)]
            ), patch.object(
                infer_tp, "infer_from_payload"
            ) as inference, patch.object(
                infer_tp, "is_main_process", return_value=True
            ), patch.object(
                infer_tp, "distributed_barrier"
            ), patch.object(
                infer_tp, "destroy_process_group"
            ):
                status = infer_tp.main()

            error = json.loads(
                (Path(temporary) / "output.errors.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )

        self.assertEqual(status, 1)
        inference.assert_not_called()
        self.assertEqual(error["operation"], "validate_prompt_record")
        self.assertIn("relative_path does not match", error["error"])

    def test_unsupported_task_is_rejected_before_tensor_parallel_inference(self) -> None:
        payload = {
            "task": "unsupported_task",
            "input": [{"role": "user", "content": "compare"}],
            "metadata": {
                "id": "scb/java/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "mask",
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "output.jsonl"
            args = Namespace(input=None, jsonl=True, output=None, output_root=None)
            with patch.object(infer_tp, "parse_args", return_value=args), patch.object(
                infer_tp, "validate_args"
            ), patch.object(
                infer_tp, "resolve_output_path", return_value=output_path
            ), patch.object(
                infer_tp, "initialize_output"
            ), patch.object(
                infer_tp, "load_payloads", return_value=[(1, payload, None)]
            ), patch.object(
                infer_tp, "infer_from_payload"
            ) as inference, patch.object(
                infer_tp, "is_main_process", return_value=True
            ), patch.object(
                infer_tp, "distributed_barrier"
            ), patch.object(
                infer_tp, "destroy_process_group"
            ):
                status = infer_tp.main()

            error = json.loads(
                (Path(temporary) / "output.errors.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )

        self.assertEqual(status, 1)
        inference.assert_not_called()
        self.assertEqual(error["operation"], "validate_prompt_record")
        self.assertEqual(error["error_category"], "input_record_error")
        self.assertIn("unsupported task", error["error"])

    def test_result_mismatch_is_rejected_before_tensor_parallel_write(self) -> None:
        config = GenerationConfig(
            max_new_tokens=16,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )
        prompt = Prompt.from_text("compare")
        payload = {
            "task": "clone_detection",
            "input": prompt.to_messages(),
            "generation_config": config.to_dict(),
            "metadata": {
                "id": "scb/java/Clone0",
                "dataset": "scb",
                "language": "java",
                "condition": "mask",
            },
        }
        mismatches = {
            "model_name": {"model_name": "other-model"},
            "model_path": {"model_path": "other/path"},
            "prompt": {"prompt": Prompt.from_text("different")},
            "generation_config": {
                "generation_config": GenerationConfig(max_new_tokens=1)
            },
        }

        for field, replacement in mismatches.items():
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                values = {
                    "text": "Yes",
                    "model_name": infer_tp.ARTIFACTS.model_name,
                    "model_path": infer_tp.ARTIFACTS.model_path,
                    "prompt": prompt,
                    "generation_config": config,
                    "metadata": {},
                    **replacement,
                }
                output_path = Path(temporary) / "output.jsonl"
                args = Namespace(input=None, jsonl=True, output=None, output_root=None)
                with patch.object(
                    infer_tp, "parse_args", return_value=args
                ), patch.object(infer_tp, "validate_args"), patch.object(
                    infer_tp, "resolve_output_path", return_value=output_path
                ), patch.object(infer_tp, "initialize_output"), patch.object(
                    infer_tp, "load_payloads", return_value=[(1, payload, None)]
                ), patch.object(
                    infer_tp,
                    "infer_from_payload",
                    return_value=InferenceResult(**values),
                ), patch.object(infer_tp, "write_result") as writer, patch.object(
                    infer_tp, "is_main_process", return_value=True
                ), patch.object(infer_tp, "distributed_barrier"), patch.object(
                    infer_tp, "destroy_process_group"
                ):
                    status = infer_tp.main()

                error = json.loads(
                    (Path(temporary) / "output.errors.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()[0]
                )
                self.assertEqual(status, 1)
                writer.assert_not_called()
                self.assertEqual(error["operation"], "validate_inference_result")
                self.assertEqual(error["error_category"], "result_validation_error")
                self.assertIn(field, error["error"])

    def test_internal_fallback_result_is_validated_and_written(self) -> None:
        config = GenerationConfig(max_new_tokens=16)
        prompt = Prompt.from_text("compare")
        payload = {
            "prompt": prompt.to_dict(),
            "generation_config": config.to_dict(),
            "internal_fallback": True,
        }
        result = InferenceResult(
            text="Yes",
            model_name=infer_tp.ARTIFACTS.model_name,
            model_path=infer_tp.ARTIFACTS.model_path,
            prompt=prompt,
            generation_config=config,
            metadata={},
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "output.jsonl"
            args = Namespace(input=None, jsonl=True, output=None, output_root=None)
            with patch.object(
                infer_tp, "parse_args", return_value=args
            ), patch.object(infer_tp, "validate_args"), patch.object(
                infer_tp, "resolve_output_path", return_value=output_path
            ), patch.object(infer_tp, "initialize_output"), patch.object(
                infer_tp, "load_payloads", return_value=[(1, payload, None)]
            ), patch.object(
                infer_tp, "infer_from_payload", return_value=result
            ), patch.object(
                infer_tp, "is_main_process", return_value=True
            ), patch.object(infer_tp, "distributed_barrier"), patch.object(
                infer_tp, "destroy_process_group"
            ):
                status = infer_tp.main()

            written = json.loads(output_path.read_text(encoding="utf-8"))
            errors = (Path(temporary) / "output.errors.jsonl").read_text(
                encoding="utf-8"
            )

        self.assertEqual(status, 0)
        self.assertEqual(written, result.to_dict())
        self.assertEqual(errors, "")


if __name__ == "__main__":
    unittest.main()
