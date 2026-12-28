from __future__ import annotations

import sys
from collections.abc import Callable, Mapping


StatusFunc = Callable[[str], None]


def make_status_printer(prefix: str) -> StatusFunc:
    def print_status(message: str) -> None:
        print(f"[{prefix}] {message}", file=sys.stderr, flush=True)

    return print_status


def usage_value(usage: object, name: str) -> int | None:
    value = getattr(usage, name, None)
    return int(value) if value is not None else None


def resolved_model_runtime(model: object) -> dict[str, object]:
    dtype = getattr(model, "dtype", None)
    if dtype is None:
        raise RuntimeError("loaded model does not expose its resolved dtype")
    device_map = getattr(model, "hf_device_map", None)
    if not isinstance(device_map, Mapping):
        raise RuntimeError("loaded model does not expose its resolved hf_device_map")
    return {
        "resolved_dtype": str(dtype),
        "resolved_device_map": {
            str(name): str(device) for name, device in device_map.items()
        },
    }
