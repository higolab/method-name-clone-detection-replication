from __future__ import annotations

import torch
from accelerate import hooks as accelerate_hooks
from accelerate.utils import operations as accelerate_operations


_accelerate_send_to_device = accelerate_operations.send_to_device


def _cpu_staged_send_to_device(tensor, device, non_blocking=False, skip_keys=None):
    if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda":
        target = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        if target.type == "cuda" and target.index != tensor.device.index:
            return tensor.cpu().to(target, non_blocking=False)
    return _accelerate_send_to_device(
        tensor,
        device,
        non_blocking=non_blocking,
        skip_keys=skip_keys,
    )


def install_cpu_staged_cuda_transfer() -> None:
    accelerate_operations.send_to_device = _cpu_staged_send_to_device
    accelerate_hooks.send_to_device = _cpu_staged_send_to_device
