from __future__ import annotations

import unittest

import torch
from unittest.mock import patch

from inference.adapters.oss.gemma4 import infer


class FakeLoadedModel:
    dtype = torch.bfloat16
    hf_device_map = {"": "cuda:0"}
    config = type("Config", (), {"_attn_implementation": "sdpa"})()

    def eval(self):
        pass


class ModelLoadTests(unittest.TestCase):
    def test_cleans_cuda_memory_before_first_model_load(self):
        events = []
        old_processor = infer._processor
        old_model = infer._model
        old_load_seconds = infer._model_load_seconds
        infer._processor = None
        infer._model = None
        infer._model_load_seconds = None
        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.cleanup_cuda_memory",
                side_effect=lambda: events.append("cleanup"),
            ), patch(
                "inference.adapters.oss.gemma4.infer.AutoProcessor.from_pretrained",
                side_effect=lambda *args, **kwargs: events.append("processor") or object(),
            ), patch(
                "inference.adapters.oss.gemma4.infer.AutoModelForCausalLM.from_pretrained",
                side_effect=lambda *args, **kwargs: events.append("model") or FakeLoadedModel(),
            ):
                infer.load_model()
        finally:
            infer._processor = old_processor
            infer._model = old_model
            infer._model_load_seconds = old_load_seconds

        self.assertEqual(events[:3], ["cleanup", "processor", "model"])


class FakeProcessor:
    def apply_chat_template(self, *args, **kwargs):
        return "prompt text"

    def decode(self, *args, **kwargs):
        return "Yes"

    def parse_response(self, response):
        return {"content": response}


def gemma_model_load(*, use_offload=False, gpu_memory_limit=None):
    return infer.GemmaModelLoad(
        processor=FakeProcessor(),
        model=FakeLoadedModel(),
        load_seconds=1.0,
        model_load_state="newly_loaded",
        offload_used=use_offload,
        offload_folder=str(infer._offload_folder) if use_offload else None,
        offload_gpu_memory=gpu_memory_limit if use_offload else None,
        offload_cpu_memory=infer._offload_cpu_memory if use_offload else None,
        attn_implementation_requested=infer._attn_implementation or None,
    )


class GenerationKwargsTests(unittest.TestCase):
    def test_disables_cache_when_generating_with_offload(self):
        calls = []
        old_model_uses_offload = infer._model_uses_offload
        infer._model_uses_offload = True

        class FakeGenerateModel:
            device = "cpu"

            def generate(self, **kwargs):
                calls.append(kwargs)
                return torch.tensor([[0, 1]])

        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.build_inputs",
                return_value={"input_ids": torch.tensor([[0]])},
            ):
                infer.generate_response(
                    FakeProcessor(),
                    FakeGenerateModel(),
                    "prompt text",
                    infer.GenerationConfig(max_new_tokens=16),
                )
        finally:
            infer._model_uses_offload = old_model_uses_offload

        self.assertIs(calls[0]["use_cache"], False)


class AttentionImplementationTests(unittest.TestCase):
    def test_passes_attention_implementation_when_requested(self):
        calls = []
        old_processor = infer._processor
        old_model = infer._model
        old_load_seconds = infer._model_load_seconds
        old_model_uses_offload = infer._model_uses_offload
        old_attn_implementation = infer._attn_implementation
        old_model_attn_implementation = infer._model_attn_implementation
        infer._processor = None
        infer._model = None
        infer._model_load_seconds = None
        infer._model_uses_offload = False
        infer._attn_implementation = "sdpa"
        infer._model_attn_implementation = None
        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.AutoProcessor.from_pretrained",
                return_value=object(),
            ), patch(
                "inference.adapters.oss.gemma4.infer.AutoModelForCausalLM.from_pretrained",
                side_effect=lambda *args, **kwargs: calls.append(kwargs) or FakeLoadedModel(),
            ):
                infer.load_model()
        finally:
            infer._processor = old_processor
            infer._model = old_model
            infer._model_load_seconds = old_load_seconds
            infer._model_uses_offload = old_model_uses_offload
            infer._attn_implementation = old_attn_implementation
            infer._model_attn_implementation = old_model_attn_implementation

        self.assertEqual(calls[0]["attn_implementation"], "sdpa")

    def test_reloads_model_when_attention_implementation_changes(self):
        old_processor = infer._processor
        old_model = infer._model
        old_load_seconds = infer._model_load_seconds
        old_model_uses_offload = infer._model_uses_offload
        old_attn_implementation = infer._attn_implementation
        old_model_attn_implementation = infer._model_attn_implementation
        infer._processor = object()
        infer._model = object()
        infer._model_load_seconds = 1.0
        infer._model_uses_offload = False
        infer._attn_implementation = "sdpa"
        infer._model_attn_implementation = None
        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.unload_model",
                side_effect=lambda: (setattr(infer, "_model", None), setattr(infer, "_model_attn_implementation", None)),
            ) as unload, patch(
                "inference.adapters.oss.gemma4.infer.AutoModelForCausalLM.from_pretrained",
                return_value=FakeLoadedModel(),
            ), patch(
                "inference.adapters.oss.gemma4.infer.cleanup_cuda_memory",
                return_value=None,
            ):
                infer.load_model()
        finally:
            infer._processor = old_processor
            infer._model = old_model
            infer._model_load_seconds = old_load_seconds
            infer._model_uses_offload = old_model_uses_offload
            infer._attn_implementation = old_attn_implementation
            infer._model_attn_implementation = old_model_attn_implementation

        unload.assert_called_once()


class RetryWithOffloadTests(unittest.TestCase):
    def test_final_oom_preserves_recovery_details(self):
        old_auto_offload_retry = infer._auto_offload_retry
        old_tp_oom_fallback = infer._tp_oom_fallback
        old_model_uses_offload = infer._model_uses_offload
        infer._auto_offload_retry = False
        infer._tp_oom_fallback = False
        infer._model_uses_offload = False
        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.load_model",
                return_value=gemma_model_load(),
            ), patch(
                "inference.adapters.oss.gemma4.infer.generate_response",
                side_effect=torch.OutOfMemoryError("oom"),
            ):
                with self.assertRaises(infer.GemmaRecoveryError) as raised:
                    infer.infer(
                        infer.Prompt.from_text("question"),
                        infer.GenerationConfig(max_new_tokens=16),
                    )
        finally:
            infer._auto_offload_retry = old_auto_offload_retry
            infer._tp_oom_fallback = old_tp_oom_fallback
            infer._model_uses_offload = old_model_uses_offload

        recovery = raised.exception.error_details["gemma_oom_recovery"]
        self.assertEqual(recovery["trigger"], "cuda_oom")
        self.assertFalse(recovery["tp_fallback_used"])
        self.assertEqual(
            recovery["load_attempts"][0]["resolved_attn_implementation"],
            "sdpa",
        )

    def test_retries_generation_with_offload_after_cuda_oom(self):
        load_calls = []
        old_model_uses_offload = infer._model_uses_offload
        old_auto_offload_retry = infer._auto_offload_retry
        old_always_offload = infer._always_offload
        infer._model_uses_offload = False
        infer._auto_offload_retry = True
        infer._always_offload = False

        def fake_load_model(*, use_offload=False, **kwargs):
            load_calls.append(use_offload)
            infer._model_uses_offload = use_offload
            return gemma_model_load(
                use_offload=use_offload,
                gpu_memory_limit=kwargs.get("gpu_memory_limit"),
            )

        fake_inputs = {"input_ids": torch.arange(3).reshape(1, 3)}
        fake_generated = torch.tensor([[0, 1, 2, 3, 4]])

        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.load_model",
                side_effect=fake_load_model,
            ), patch(
                "inference.adapters.oss.gemma4.infer.unload_model",
                side_effect=lambda: setattr(infer, "_model_uses_offload", False),
            ), patch(
                "inference.adapters.oss.gemma4.infer.generate_response",
                side_effect=[torch.OutOfMemoryError("oom"), (fake_inputs, fake_generated, 2.0)],
            ):
                result = infer.infer_from_payload({"prompt": {"messages": [{"role": "user", "content": "hi"}]}})
        finally:
            infer._model_uses_offload = old_model_uses_offload
            infer._auto_offload_retry = old_auto_offload_retry
            infer._always_offload = old_always_offload

        self.assertEqual(load_calls, [False, True])
        self.assertTrue(result.metadata["oom_retry"])
        self.assertTrue(result.metadata["offload_used"])
        self.assertEqual(result.text, "Yes")

    def test_retries_offload_only_with_configured_gpu_budgets(self):
        load_calls = []
        old_model_uses_offload = infer._model_uses_offload
        old_auto_offload_retry = infer._auto_offload_retry
        old_always_offload = infer._always_offload
        old_offload_gpu_memory = infer._offload_gpu_memory
        old_retry_gpu_memory = infer._offload_retry_gpu_memory
        infer._model_uses_offload = False
        infer._auto_offload_retry = True
        infer._always_offload = False
        infer._offload_gpu_memory = "8GiB"
        infer._offload_retry_gpu_memory = []

        def fake_load_model(*, use_offload=False, gpu_memory_limit=None, **kwargs):
            load_calls.append((use_offload, gpu_memory_limit))
            infer._model_uses_offload = use_offload
            return gemma_model_load(
                use_offload=use_offload,
                gpu_memory_limit=gpu_memory_limit,
            )

        fake_inputs = {"input_ids": torch.arange(3).reshape(1, 3)}
        fake_generated = torch.tensor([[0, 1, 2, 3, 4]])

        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.load_model",
                side_effect=fake_load_model,
            ), patch(
                "inference.adapters.oss.gemma4.infer.unload_model",
                side_effect=lambda: setattr(infer, "_model_uses_offload", False),
            ), patch(
                "inference.adapters.oss.gemma4.infer.generate_response",
                side_effect=[
                    torch.OutOfMemoryError("normal oom"),
                    (fake_inputs, fake_generated, 2.0),
                ],
            ):
                result = infer.infer_from_payload({"prompt": {"messages": [{"role": "user", "content": "hi"}]}})
        finally:
            infer._model_uses_offload = old_model_uses_offload
            infer._auto_offload_retry = old_auto_offload_retry
            infer._always_offload = old_always_offload
            infer._offload_gpu_memory = old_offload_gpu_memory
            infer._offload_retry_gpu_memory = old_retry_gpu_memory

        self.assertEqual(load_calls, [(False, None), (True, "8GiB")])
        self.assertTrue(result.metadata["oom_retry"])
        self.assertTrue(result.metadata["offload_used"])
        self.assertEqual(result.metadata["offload_gpu_memory"], "8GiB")
        self.assertEqual(result.text, "Yes")

    def test_default_offload_uses_8gib_without_lower_retry_budget(self):
        self.assertEqual(infer.DEFAULT_OFFLOAD_GPU_MEMORY, "8GiB")
        self.assertEqual(infer.DEFAULT_OFFLOAD_RETRY_GPU_MEMORY, [])

    def test_uses_tensor_parallel_fallback_after_offload_retries_are_exhausted(self):
        load_calls = []
        old_model_uses_offload = infer._model_uses_offload
        old_auto_offload_retry = infer._auto_offload_retry
        old_always_offload = infer._always_offload
        old_offload_gpu_memory = infer._offload_gpu_memory
        old_retry_gpu_memory = infer._offload_retry_gpu_memory
        old_tp_oom_fallback = infer._tp_oom_fallback
        infer._model_uses_offload = False
        infer._auto_offload_retry = True
        infer._always_offload = False
        infer._offload_gpu_memory = "8GiB"
        infer._offload_retry_gpu_memory = []
        infer._tp_oom_fallback = True

        def fake_load_model(*, use_offload=False, gpu_memory_limit=None, **kwargs):
            load_calls.append((use_offload, gpu_memory_limit))
            infer._model_uses_offload = use_offload
            return gemma_model_load(
                use_offload=use_offload,
                gpu_memory_limit=gpu_memory_limit,
            )

        fallback_result = infer.InferenceResult(
            text="No",
            model_name="gemma4-tp",
            model_path=infer.MODEL_PATH,
            prompt=infer.Prompt.from_dict({"messages": [{"role": "user", "content": "hi"}]}),
            generation_config=infer.GenerationConfig(max_new_tokens=16),
            metadata={"tp_fallback_used": True},
        )

        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.load_model",
                side_effect=fake_load_model,
            ), patch(
                "inference.adapters.oss.gemma4.infer.unload_model",
                side_effect=lambda: setattr(infer, "_model_uses_offload", False),
            ), patch(
                "inference.adapters.oss.gemma4.infer.generate_response",
                side_effect=[
                    torch.OutOfMemoryError("normal oom"),
                    torch.OutOfMemoryError("offload oom"),
                ],
            ), patch(
                "inference.adapters.oss.gemma4.infer.run_tensor_parallel_fallback",
                return_value=fallback_result,
            ) as fallback:
                result = infer.infer_from_payload({"prompt": {"messages": [{"role": "user", "content": "hi"}]}})
        finally:
            infer._model_uses_offload = old_model_uses_offload
            infer._auto_offload_retry = old_auto_offload_retry
            infer._always_offload = old_always_offload
            infer._offload_gpu_memory = old_offload_gpu_memory
            infer._offload_retry_gpu_memory = old_retry_gpu_memory
            infer._tp_oom_fallback = old_tp_oom_fallback

        self.assertEqual(load_calls, [(False, None), (True, "8GiB")])
        fallback.assert_called_once()
        recovery = fallback.call_args.args[2]
        self.assertEqual(recovery["trigger"], "cuda_oom")
        self.assertEqual(recovery["offload_attempted_gpu_memory"], ["8GiB"])
        self.assertFalse(recovery["tp_fallback_used"])
        self.assertEqual(len(recovery["load_attempts"]), 2)
        self.assertEqual(
            recovery["load_attempts"][0]["resolved_device_map"],
            {"": "cuda:0"},
        )
        self.assertFalse(recovery["load_attempts"][0]["offload_used"])
        self.assertTrue(recovery["load_attempts"][1]["offload_used"])
        self.assertEqual(result.text, "No")
        self.assertTrue(result.metadata["tp_fallback_used"])


class OffloadLoadTests(unittest.TestCase):
    def test_loads_model_with_offload_options_when_requested(self):
        calls = []
        old_processor = infer._processor
        old_model = infer._model
        old_load_seconds = infer._model_load_seconds
        old_model_uses_offload = infer._model_uses_offload
        infer._processor = None
        infer._model = None
        infer._model_load_seconds = None
        infer._model_uses_offload = False
        try:
            with patch(
                "inference.adapters.oss.gemma4.infer.AutoProcessor.from_pretrained",
                return_value=object(),
            ), patch(
                "inference.adapters.oss.gemma4.infer.AutoModelForCausalLM.from_pretrained",
                side_effect=lambda *args, **kwargs: calls.append(kwargs) or FakeLoadedModel(),
            ), patch(
                "inference.adapters.oss.gemma4.infer.torch.cuda.ipc_collect",
            ), patch(
                "inference.adapters.oss.gemma4.infer.torch.cuda.is_available",
                return_value=True,
            ), patch(
                "inference.adapters.oss.gemma4.infer.torch.cuda.device_count",
                return_value=4,
            ):
                infer.load_model(
                    use_offload=True,
                    offload_folder="/tmp/gemma4-offload-test",
                    gpu_memory_limit="30GiB",
                    cpu_memory_limit="64GiB",
                )
        finally:
            infer._processor = old_processor
            infer._model = old_model
            infer._model_load_seconds = old_load_seconds
            infer._model_uses_offload = old_model_uses_offload

        self.assertEqual(calls[0]["offload_folder"], "/tmp/gemma4-offload-test")
        self.assertTrue(calls[0]["offload_state_dict"])
        self.assertEqual(calls[0]["max_memory"], {0: "30GiB", 1: "30GiB", 2: "30GiB", 3: "30GiB", "cpu": "64GiB"})


if __name__ == "__main__":
    unittest.main()
