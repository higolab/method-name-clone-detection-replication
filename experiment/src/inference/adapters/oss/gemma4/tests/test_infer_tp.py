from __future__ import annotations

import unittest
from unittest.mock import patch

from inference.adapters.oss.gemma4 import infer_tp
from inference.adapters.runtime.schema import GenerationConfig, Prompt


class FakeLoadedModel:
    device = "cuda:0"
    dtype = "torch.bfloat16"
    _tp_plan = {"layers.*.self_attn.q_proj": "colwise"}
    config = type("Config", (), {"_attn_implementation": "sdpa"})()

    def eval(self):
        pass


class FakeProcessor:
    def apply_chat_template(self, *args, **kwargs):
        return "prompt text"

    def decode(self, *args, **kwargs):
        return "Yes"

    def parse_response(self, response):
        return {"content": response}


class TensorParallelLoadTests(unittest.TestCase):
    def test_loads_model_with_tensor_parallel_plan(self):
        calls = []
        old_processor = infer_tp._processor
        old_model = infer_tp._model
        old_load_seconds = infer_tp._model_load_seconds
        infer_tp._processor = None
        infer_tp._model = None
        infer_tp._model_load_seconds = None
        try:
            with patch(
                "inference.adapters.oss.gemma4.infer_tp.AutoProcessor.from_pretrained",
                return_value=object(),
            ), patch(
                "inference.adapters.oss.gemma4.infer_tp.AutoModelForCausalLM.from_pretrained",
                side_effect=lambda *args, **kwargs: calls.append(kwargs) or FakeLoadedModel(),
            ):
                infer_tp.load_model()
        finally:
            infer_tp._processor = old_processor
            infer_tp._model = old_model
            infer_tp._model_load_seconds = old_load_seconds

        self.assertEqual(calls[0]["tp_plan"], "auto")
        self.assertEqual(calls[0]["dtype"], "auto")
        self.assertNotIn("device_map", calls[0])


class DistributedRoleTests(unittest.TestCase):
    def test_rank_zero_is_main_process(self):
        with patch.dict("inference.adapters.oss.gemma4.infer_tp.os.environ", {"RANK": "0"}):
            self.assertTrue(infer_tp.is_main_process())

    def test_nonzero_rank_is_not_main_process(self):
        with patch.dict("inference.adapters.oss.gemma4.infer_tp.os.environ", {"RANK": "1"}):
            self.assertFalse(infer_tp.is_main_process())


class TensorParallelMetadataTests(unittest.TestCase):
    def test_records_requested_and_resolved_runtime(self):
        inputs = {"input_ids": infer_tp.torch.tensor([[1, 2]])}
        generated = infer_tp.torch.tensor([[1, 2, 3]])
        with patch.dict(
            "inference.adapters.oss.gemma4.infer_tp.os.environ",
            {"RANK": "0", "WORLD_SIZE": "2", "GEMMA4_TP_NPROC": "2"},
            clear=True,
        ), patch(
            "inference.adapters.oss.gemma4.infer_tp.load_model",
            return_value=(
                FakeProcessor(),
                FakeLoadedModel(),
                1.0,
                "newly_loaded",
            ),
        ), patch(
            "inference.adapters.oss.gemma4.infer_tp.generate_response",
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
        self.assertFalse(metadata["gemma_oom_recovery"]["tp_fallback_used"])


if __name__ == "__main__":
    unittest.main()
