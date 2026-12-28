from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from inference.adapters.runtime.results import legacy_result_payload
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt


def load_gemma_infer():
    """Import the real adapter without requiring its heavyweight runtime dependencies."""
    torch = types.ModuleType("torch")
    torch.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        device_count=lambda: 0,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    torch.inference_mode = nullcontext

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = type("AutoModelForCausalLM", (), {})
    transformers.AutoProcessor = type("AutoProcessor", (), {})

    operations = types.ModuleType("accelerate.utils.operations")
    operations.send_to_device = lambda value, *_args, **_kwargs: value
    utils = types.ModuleType("accelerate.utils")
    utils.operations = operations
    hooks = types.ModuleType("accelerate.hooks")
    hooks.send_to_device = operations.send_to_device
    accelerate = types.ModuleType("accelerate")
    accelerate.hooks = hooks
    accelerate.utils = utils

    with patch.dict(
        sys.modules,
        {
            "accelerate": accelerate,
            "accelerate.hooks": hooks,
            "accelerate.utils": utils,
            "accelerate.utils.operations": operations,
            "torch": torch,
            "transformers": transformers,
        },
    ):
        return importlib.import_module("inference.adapters.oss.gemma4.infer")


infer = load_gemma_infer()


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
    dtype = "torch.bfloat16"
    hf_device_map = {"": "cuda:0"}
    config = type("Config", (), {"_attn_implementation": "sdpa"})()


class FakeLoadableModel(FakeModel):
    def eval(self) -> None:
        pass


def gemma_model_load(
    processor: object | None = None,
    model: object | None = None,
    load_seconds: float = 1.0,
    *,
    offload_used: bool = False,
    offload_gpu_memory: str | None = None,
) -> object:
    return infer.GemmaModelLoad(
        processor=processor or FakeProcessor(),
        model=model or FakeModel(),
        load_seconds=load_seconds,
        model_load_state="newly_loaded",
        offload_used=offload_used,
        offload_folder=str(infer._offload_folder) if offload_used else None,
        offload_gpu_memory=offload_gpu_memory if offload_used else None,
        offload_cpu_memory=infer._offload_cpu_memory if offload_used else None,
        attn_implementation_requested=infer._attn_implementation or None,
    )


class GemmaFallbackIdentityTest(unittest.TestCase):
    def test_offload_cache_identity_uses_resolved_loaded_settings(self) -> None:
        model_loads: list[dict[str, object]] = []

        def load_fake_model(*_args, **kwargs):
            model_loads.append(kwargs)
            return FakeLoadableModel()

        with tempfile.TemporaryDirectory() as temporary:
            offload_folder = Path(temporary) / "offload"
            with patch.object(infer, "_processor", None), patch.object(
                infer, "_model", None
            ), patch.object(infer, "_model_load_seconds", None), patch.object(
                infer, "_model_uses_offload", False
            ), patch.object(
                infer, "_model_attn_implementation", None
            ), patch.object(
                infer, "_model_offload_folder", None, create=True
            ), patch.object(
                infer, "_model_offload_gpu_memory", None, create=True
            ), patch.object(
                infer, "_model_offload_cpu_memory", None, create=True
            ), patch.object(
                infer.AutoProcessor,
                "from_pretrained",
                return_value=FakeProcessor(),
                create=True,
            ), patch.object(
                infer.AutoModelForCausalLM,
                "from_pretrained",
                side_effect=load_fake_model,
                create=True,
            ):
                first = infer.load_model(
                    use_offload=True,
                    offload_folder=offload_folder,
                    gpu_memory_limit="8GiB",
                    cpu_memory_limit="64GiB",
                )
                reused = infer.load_model(
                    use_offload=True,
                    offload_folder=offload_folder,
                    gpu_memory_limit="8GiB",
                    cpu_memory_limit="64GiB",
                )
                changed_budget = infer.load_model(
                    use_offload=True,
                    offload_folder=offload_folder,
                    gpu_memory_limit="6GiB",
                    cpu_memory_limit="64GiB",
                )

        self.assertEqual(first.model_load_state, "newly_loaded")
        self.assertEqual(first.offload_gpu_memory, "8GiB")
        self.assertEqual(first.offload_cpu_memory, "64GiB")
        self.assertEqual(first.offload_folder, str(offload_folder))
        self.assertEqual(reused.model_load_state, "reused")
        self.assertEqual(reused.offload_gpu_memory, "8GiB")
        self.assertEqual(changed_budget.model_load_state, "newly_loaded")
        self.assertEqual(changed_budget.offload_gpu_memory, "6GiB")
        self.assertEqual(len(model_loads), 2)

    def test_inference_records_actual_model_load_settings(self) -> None:
        model_load = infer.GemmaModelLoad(
            processor=FakeProcessor(),
            model=FakeModel(),
            load_seconds=1.0,
            model_load_state="reused",
            offload_used=True,
            offload_folder="/actual/offload",
            offload_gpu_memory="8GiB",
            offload_cpu_memory="64GiB",
            attn_implementation_requested="sdpa",
        )
        with patch.object(
            infer, "load_model", return_value=model_load
        ), patch.object(
            infer,
            "generate_response",
            return_value=(
                {"input_ids": FakeTokenIds([1, 2])},
                FakeTokenIds([1, 2, 3]),
                2.0,
            ),
        ), patch.object(infer, "_always_offload", False), patch.object(
            infer, "_model_uses_offload", False
        ), patch.object(
            infer, "_offload_gpu_memory", "30GiB"
        ):
            result = infer.infer(
                Prompt.from_text("question"),
                GenerationConfig(max_new_tokens=16),
            )

        metadata = result.metadata
        self.assertEqual(metadata["model_load_state"], "reused")
        self.assertTrue(metadata["offload_used"])
        self.assertEqual(metadata["offload_folder"], "/actual/offload")
        self.assertEqual(metadata["offload_gpu_memory"], "8GiB")
        self.assertEqual(metadata["offload_cpu_memory"], "64GiB")
        attempt = metadata["gemma_oom_recovery"]["load_attempts"][0]
        self.assertEqual(attempt["model_load_state"], "reused")
        self.assertEqual(attempt["offload_gpu_memory"], "8GiB")

    def test_prompt_formatting_failure_has_distinct_chained_operation(self) -> None:
        class FormattingFailureProcessor(FakeProcessor):
            def apply_chat_template(self, *args, **kwargs):
                raise RuntimeError("format failed")

        with patch.object(
            infer,
            "load_model",
            return_value=gemma_model_load(processor=FormattingFailureProcessor()),
        ), patch.object(infer, "_always_offload", False), patch.object(
            infer, "_model_uses_offload", False
        ):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(details["failed_operation"], "format_prompt")
        self.assertEqual(details["underlying_error_type"], "RuntimeError")
        self.assertEqual(details["underlying_error"], "format failed")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_response_decoding_failure_has_distinct_chained_operation(self) -> None:
        class DecodeFailureProcessor(FakeProcessor):
            def decode(self, *args, **kwargs):
                raise RuntimeError("decode failed")

        with patch.object(
            infer,
            "load_model",
            return_value=gemma_model_load(processor=DecodeFailureProcessor()),
        ), patch.object(
            infer,
            "generate_response",
            return_value=(
                {"input_ids": FakeTokenIds([1, 2])},
                FakeTokenIds([1, 2, 3]),
                2.0,
            ),
        ), patch.object(infer, "_always_offload", False), patch.object(
            infer, "_model_uses_offload", False
        ):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(details["failed_operation"], "decode_response")
        self.assertEqual(details["generation_seconds"], 2.0)
        self.assertEqual(details["underlying_error"], "decode failed")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_result_runtime_provenance_failure_has_distinct_chained_operation(
        self,
    ) -> None:
        runtime = {
            "resolved_dtype": "torch.bfloat16",
            "resolved_device_map": {"": "cuda:0"},
        }
        with patch.object(
            infer,
            "load_model",
            return_value=gemma_model_load(),
        ), patch.object(
            infer,
            "generate_response",
            return_value=(
                {"input_ids": FakeTokenIds([1, 2])},
                FakeTokenIds([1, 2, 3]),
                2.0,
            ),
        ), patch.object(
            infer,
            "resolved_model_runtime",
            side_effect=[runtime, RuntimeError("runtime provenance failed")],
        ), patch.object(infer, "_always_offload", False), patch.object(
            infer, "_model_uses_offload", False
        ):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.infer(
                    Prompt.from_text("question"),
                    GenerationConfig(max_new_tokens=16),
                )

        details = raised.exception.error_details
        self.assertEqual(details["failed_operation"], "collect_runtime_provenance")
        self.assertEqual(details["generation_seconds"], 2.0)
        self.assertEqual(details["underlying_error"], "runtime provenance failed")
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_model_load_oom_retries_offload_and_records_failed_attempt(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        calls = 0

        def load_model(*, use_offload=False, gpu_memory_limit=None, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise infer.torch.OutOfMemoryError("load oom")
            infer._model_uses_offload = use_offload
            return gemma_model_load(
                offload_used=use_offload,
                offload_gpu_memory=gpu_memory_limit,
            )

        old_model_uses_offload = infer._model_uses_offload
        try:
            with patch.object(infer, "load_model", side_effect=load_model), patch.object(
                infer,
                "generate_response",
                return_value=(
                    {"input_ids": FakeTokenIds([1, 2])},
                    FakeTokenIds([1, 2, 3]),
                    2.0,
                ),
            ), patch.object(
                infer, "offload_gpu_memory_candidates", return_value=["8GiB"]
            ), patch.object(infer, "_always_offload", False), patch.object(
                infer, "_auto_offload_retry", True
            ), patch.object(infer, "_tp_oom_fallback", False):
                result = infer.infer(prompt, config)
        finally:
            infer._model_uses_offload = old_model_uses_offload

        recovery = result.metadata["gemma_oom_recovery"]
        self.assertEqual(recovery["trigger"], "cuda_oom")
        self.assertEqual(
            [attempt["outcome"] for attempt in recovery["load_attempts"]],
            ["error", "success"],
        )
        self.assertGreaterEqual(recovery["load_attempts"][0]["load_seconds"], 0.0)
        self.assertEqual(recovery["offload_attempted_gpu_memory"], ["8GiB"])

    def test_generation_oom_continues_after_offload_reload_oom(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        load_calls = 0

        def load_model(*, use_offload=False, gpu_memory_limit=None, **_kwargs):
            nonlocal load_calls
            load_calls += 1
            if load_calls == 2:
                raise infer.torch.OutOfMemoryError("8GiB reload oom")
            infer._model_uses_offload = use_offload
            return gemma_model_load(
                offload_used=use_offload,
                offload_gpu_memory=gpu_memory_limit,
            )

        generated = (
            {"input_ids": FakeTokenIds([1, 2])},
            FakeTokenIds([1, 2, 3]),
            2.0,
        )
        old_model_uses_offload = infer._model_uses_offload
        try:
            with patch.object(infer, "load_model", side_effect=load_model), patch.object(
                infer,
                "generate_response",
                side_effect=[infer.torch.OutOfMemoryError("generation oom"), generated],
            ), patch.object(
                infer, "offload_gpu_memory_candidates", return_value=["8GiB", "6GiB"]
            ), patch.object(infer, "_auto_offload_retry", True), patch.object(
                infer, "_tp_oom_fallback", False
            ), patch.object(infer, "_model_uses_offload", False):
                result = infer.infer(prompt, config)
        finally:
            infer._model_uses_offload = old_model_uses_offload

        recovery = result.metadata["gemma_oom_recovery"]
        self.assertEqual(
            recovery["offload_attempted_gpu_memory"], ["8GiB", "6GiB"]
        )
        self.assertEqual(
            [attempt["outcome"] for attempt in recovery["load_attempts"]],
            ["success", "error", "success"],
        )

    def test_final_oom_preserves_recovery_details(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        with patch.object(
            infer, "load_model", return_value=gemma_model_load()
        ), patch.object(
            infer,
            "generate_response",
            side_effect=infer.torch.OutOfMemoryError("oom"),
        ), patch.object(infer, "_auto_offload_retry", False), patch.object(
            infer, "_tp_oom_fallback", False
        ), patch.object(infer, "_model_uses_offload", False):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.infer(prompt, config)

        recovery = raised.exception.error_details["gemma_oom_recovery"]
        self.assertEqual(recovery["trigger"], "cuda_oom")
        self.assertFalse(recovery["tp_fallback_used"])
        self.assertEqual(
            recovery["load_attempts"][0]["resolved_attn_implementation"],
            "sdpa",
        )

    def test_tp_fallback_is_not_marked_used_before_success(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        fallback_result = InferenceResult(
            text="Yes",
            model_name=infer.MODEL_NAME,
            model_path=infer.MODEL_PATH,
            prompt=prompt,
            generation_config=config,
            metadata={},
        )
        with patch.object(
            infer,
            "load_model",
            side_effect=infer.torch.OutOfMemoryError("oom"),
        ), patch.object(infer, "_auto_offload_retry", False), patch.object(
            infer, "_tp_oom_fallback", True
        ), patch.object(
            infer, "run_tensor_parallel_fallback", return_value=fallback_result
        ) as fallback:
            infer.infer(prompt, config)

        recovery = fallback.call_args.args[2]
        self.assertFalse(recovery["tp_fallback_used"])

    def test_tensor_parallel_failure_preserves_recovery_settings(self) -> None:
        prompt = Prompt.from_dict(
            {"messages": [{"role": "user", "content": "compare"}]}
        )
        config = GenerationConfig(max_new_tokens=16)
        recovery = {
            "trigger": "cuda_oom",
            "offload_attempted_gpu_memory": ["8GiB"],
            "tp_nproc_requested": "4",
        }
        failure = infer.subprocess.CalledProcessError(9, ["torchrun"])

        with patch.object(infer.subprocess, "run", side_effect=failure):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.run_tensor_parallel_fallback(prompt, config, recovery)

        self.assertEqual(
            raised.exception.error_details["gemma_oom_recovery"], recovery
        )
        self.assertEqual(raised.exception.error_details["tp_exit_code"], 9)

    def test_tensor_parallel_launch_error_preserves_recovery_settings(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        recovery = {"trigger": "cuda_oom", "load_attempts": []}

        with patch.object(infer.subprocess, "run", side_effect=OSError("cannot launch")):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.run_tensor_parallel_fallback(prompt, config, recovery)

        details = raised.exception.error_details
        self.assertEqual(details["gemma_oom_recovery"], recovery)
        self.assertEqual(details["failed_operation"], "launch_tensor_parallel_fallback")
        self.assertEqual(details["underlying_error"], "cannot launch")

    def test_tensor_parallel_malformed_output_preserves_parse_failure(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        recovery = {"trigger": "cuda_oom", "tp_nproc_requested": "2"}

        def write_malformed(command, **_kwargs):
            output_root = Path(command[command.index("--output-root") + 1])
            output_name = command[command.index("--output") + 1]
            (output_root / output_name).write_text("not-json\n", encoding="utf-8")

        with patch.object(infer.subprocess, "run", side_effect=write_malformed):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.run_tensor_parallel_fallback(prompt, config, recovery)

        details = raised.exception.error_details
        self.assertEqual(details["gemma_oom_recovery"], recovery)
        self.assertEqual(details["tp_output_error_type"], "JSONDecodeError")
        self.assertIn("Expecting value", details["tp_output_error"])

    def test_tensor_parallel_non_object_output_preserves_parse_failure(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        recovery = {"trigger": "cuda_oom", "load_attempts": []}

        def write_non_object(command, **_kwargs):
            output_root = Path(command[command.index("--output-root") + 1])
            output_name = command[command.index("--output") + 1]
            (output_root / output_name).write_text("[]\n", encoding="utf-8")

        with patch.object(infer.subprocess, "run", side_effect=write_non_object):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.run_tensor_parallel_fallback(prompt, config, recovery)

        details = raised.exception.error_details
        self.assertEqual(details["gemma_oom_recovery"], recovery)
        self.assertEqual(details["tp_output_error_type"], "TypeError")

    def test_tensor_parallel_invalid_metadata_preserves_recovery(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        recovery = {"trigger": "cuda_oom", "load_attempts": []}
        invalid = InferenceResult(
            text="Yes",
            model_name="gemma4-tp",
            model_path=infer.MODEL_PATH,
            prompt=prompt,
            generation_config=config,
            metadata=None,
        )

        def write_invalid_metadata(command, **_kwargs):
            output_root = Path(command[command.index("--output-root") + 1])
            output_name = command[command.index("--output") + 1]
            (output_root / output_name).write_text(
                json.dumps(invalid.to_dict()) + "\n", encoding="utf-8"
            )

        with patch.object(infer.subprocess, "run", side_effect=write_invalid_metadata):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.run_tensor_parallel_fallback(prompt, config, recovery)

        details = raised.exception.error_details
        self.assertEqual(details["gemma_oom_recovery"], recovery)
        self.assertEqual(details["tp_output_error"], "metadata must be an object")

    def test_tensor_parallel_output_must_match_requested_model_and_prompt(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        recovery = {"trigger": "cuda_oom", "load_attempts": []}
        wrong = InferenceResult(
            text="Yes",
            model_name="other-model",
            model_path=infer.MODEL_PATH,
            prompt=prompt,
            generation_config=config,
            metadata={"gemma_oom_recovery": {"load_attempts": []}},
        )

        def write_result(command, **_kwargs):
            output_root = Path(command[command.index("--output-root") + 1])
            output_name = command[command.index("--output") + 1]
            (output_root / output_name).write_text(
                json.dumps(wrong.to_dict()) + "\n", encoding="utf-8"
            )

        with patch.object(infer.subprocess, "run", side_effect=write_result):
            with self.assertRaisesRegex(
                infer.GemmaRecoveryError, "different backend model"
            ):
                infer.run_tensor_parallel_fallback(prompt, config, recovery)

    def test_offload_reload_failure_preserves_attempt_and_cause(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        with patch.object(
            infer,
            "load_model",
            side_effect=[
                gemma_model_load(),
                RuntimeError("offload load failed"),
            ],
        ), patch.object(
            infer,
            "generate_response",
            side_effect=infer.torch.OutOfMemoryError("oom"),
        ), patch.object(
            infer, "offload_gpu_memory_candidates", return_value=["8GiB"]
        ), patch.object(infer, "_auto_offload_retry", True), patch.object(
            infer, "_tp_oom_fallback", False
        ), patch.object(infer, "_model_uses_offload", False):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.infer(prompt, config)

        details = raised.exception.error_details
        self.assertEqual(details["failed_operation"], "load_offload_retry_model")
        self.assertEqual(details["failed_offload_gpu_memory"], "8GiB")
        self.assertEqual(details["underlying_error"], "offload load failed")
        self.assertEqual(
            details["gemma_oom_recovery"]["offload_attempted_gpu_memory"],
            ["8GiB"],
        )
        failed_attempt = details["gemma_oom_recovery"]["load_attempts"][-1]
        self.assertEqual(failed_attempt["outcome"], "error")
        self.assertEqual(failed_attempt["offload_gpu_memory"], "8GiB")
        self.assertEqual(failed_attempt["error"], "offload load failed")

    def test_runtime_provenance_failure_preserves_load_attempt(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(max_new_tokens=16)
        with patch.object(
            infer,
            "load_model",
            return_value=gemma_model_load(load_seconds=1.25),
        ), patch.object(
            infer,
            "resolved_model_runtime",
            side_effect=RuntimeError("missing device map"),
        ), patch.object(infer, "_always_offload", False), patch.object(
            infer, "_model_uses_offload", False
        ):
            with self.assertRaises(infer.GemmaRecoveryError) as raised:
                infer.infer(prompt, config)

        details = raised.exception.error_details
        self.assertEqual(details["failed_operation"], "collect_load_runtime_provenance")
        self.assertEqual(details["underlying_error"], "missing device map")
        attempt = details["gemma_oom_recovery"]["load_attempts"][0]
        self.assertEqual(attempt["outcome"], "error")
        self.assertEqual(attempt["load_seconds"], 1.25)
        self.assertEqual(attempt["error"], "missing device map")

    def test_normal_and_tp_fallback_rows_share_logical_model_identity(self) -> None:
        prompt = Prompt.from_text("question")
        config = GenerationConfig(
            max_new_tokens=16,
            temperature=0.0,
            top_p=0.9,
            top_k=10,
        )

        with patch.object(
            infer,
            "load_model",
            return_value=gemma_model_load(load_seconds=1.25),
        ), patch.object(
            infer,
            "generate_response",
            return_value=(
                {"input_ids": FakeTokenIds([10, 11, 12])},
                FakeTokenIds([10, 11, 12, 20, 21]),
                2.5,
            ),
        ), patch.object(infer, "_always_offload", False), patch.object(
            infer, "_model_uses_offload", False
        ):
            normal_result = infer.infer(prompt, config)

        tp_result = InferenceResult(
            text="No",
            model_name="gemma4-tp",
            model_path=infer.MODEL_PATH,
            prompt=prompt,
            generation_config=config,
            metadata={
                "input_tokens": 3,
                "output_tokens": 1,
                "total_tokens": 4,
                "load_seconds": 3.5,
                "generation_seconds": 4.5,
                "backend": "transformers_tp",
                "tensor_parallel_world_size": 4,
                "gemma_oom_recovery": {
                    "load_attempts": [{"backend": "transformers_tp"}],
                    "tp_nproc_requested": "2",
                },
            },
        )

        def run_tp(command, *, cwd, env, check):
            self.assertTrue(check)
            self.assertEqual(cwd, infer.MODEL_DIR)
            self.assertTrue(hasattr(infer, "sys"))
            self.assertEqual(
                command[:5],
                [
                    str(Path(infer.sys.executable).with_name("torchrun")),
                    "--standalone",
                    "--nproc-per-node",
                    "2",
                    str(infer.MODEL_DIR / "infer_tp.py"),
                ],
            )
            self.assertEqual(env["GEMMA4_TP_NPROC"], "2")
            input_path = Path(command[command.index("--input") + 1])
            output_root = Path(command[command.index("--output-root") + 1])
            output_name = command[command.index("--output") + 1]
            input_payload = json.loads(input_path.read_text(encoding="utf-8"))
            self.assertEqual(input_payload["generation_config"], config.to_dict())
            (output_root / output_name).write_text(
                json.dumps(tp_result.to_dict()) + "\n",
                encoding="utf-8",
            )

        recovery = {
            "trigger": "cuda_oom",
            "load_attempts": [],
            "tp_nproc_requested": "2",
        }
        with patch.object(infer, "_tp_nproc", "2"), patch.object(
            infer.subprocess, "run", side_effect=run_tp
        ):
            fallback_result = infer.run_tensor_parallel_fallback(
                prompt, config, recovery
            )

        rows = [
            legacy_result_payload(
                normal_result,
                {
                    "id": "normal",
                    "input": prompt.to_messages(),
                    "metadata": {
                        "id": "normal",
                        "dataset": "fixture",
                        "language": "java",
                        "condition": "mask",
                    },
                },
            ),
            legacy_result_payload(
                fallback_result,
                {
                    "id": "fallback",
                    "input": prompt.to_messages(),
                    "metadata": {
                        "id": "fallback",
                        "dataset": "fixture",
                        "language": "java",
                        "condition": "mask",
                    },
                },
            ),
        ]

        self.assertEqual({row["model_name"] for row in rows}, {"gemma4"})
        self.assertEqual(
            [row["metadata"]["dataset_metadata"]["condition"] for row in rows],
            ["mask", "mask"],
        )
        self.assertEqual(
            list(rows[1]),
            ["text", "model_name", "model_path", "prompt", "generation_config", "metadata"],
        )
        self.assertEqual(rows[1]["generation_config"], config.to_dict())
        self.assertEqual(rows[1]["metadata"]["input_tokens"], 3)
        self.assertEqual(rows[1]["metadata"]["output_tokens"], 1)
        self.assertEqual(rows[1]["metadata"]["total_tokens"], 4)
        self.assertNotIn("load_seconds", rows[1]["metadata"])
        self.assertNotIn("generation_seconds", rows[1]["metadata"])
        self.assertEqual(rows[1]["metadata"]["backend"], "transformers_tp")
        self.assertEqual(rows[1]["metadata"]["backend_model_name"], "gemma4-tp")
        self.assertTrue(rows[1]["metadata"]["tp_fallback_used"])
        combined = rows[1]["metadata"]["gemma_oom_recovery"]
        self.assertTrue(combined["tp_fallback_used"])
        self.assertEqual(
            combined["load_attempts"], [{"backend": "transformers_tp"}]
        )
        self.assertEqual(
            rows[0]["metadata"]["resolved_attn_implementation"], "sdpa"
        )
        self.assertEqual(rows[0]["metadata"]["dtype_requested"], "auto")
        self.assertEqual(rows[0]["metadata"]["device_map_requested"], "auto")


if __name__ == "__main__":
    unittest.main()
