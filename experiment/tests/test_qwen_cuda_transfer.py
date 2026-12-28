from __future__ import annotations

import unittest

try:
    import torch
    from accelerate import hooks as accelerate_hooks

    from inference.adapters.oss.qwen3_6 import infer as qwen_infer  # noqa: F401
except ModuleNotFoundError:
    torch = None
    accelerate_hooks = None
else:
    class _CpuStage:
        def to(self, device, non_blocking=False):
            return ("cpu_staged", str(torch.device(device)), non_blocking)


    class _CudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_subclass(cls, torch.empty(0), False)

        @property
        def device(self):
            return torch.device("cuda:0")

        def cpu(self):
            return _CpuStage()

        def to(self, device, non_blocking=False):
            return ("direct", str(device), non_blocking)


class QwenCudaTransferTest(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "Qwen runtime dependencies are not installed")
    def test_cross_gpu_values_are_staged_through_cpu(self) -> None:
        transferred = accelerate_hooks.send_to_device(_CudaTensor(), 1)

        self.assertEqual(transferred, ("cpu_staged", "cuda:1", False))


if __name__ == "__main__":
    unittest.main()
