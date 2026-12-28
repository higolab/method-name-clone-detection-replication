from __future__ import annotations

import gc
import json
import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from inference.adapters.runtime.inference_artifacts import InferenceArtifacts
from inference.adapters.runtime.inference_contract import (
    inference_request,
    normalize_prompt_record,
    validate_inference_result,
)
from inference.adapters.runtime.inference_errors import InferenceErrorFactory
from inference.adapters.runtime.results import legacy_result_payload, validate_task, valid_result
from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from inference.adapters.runtime.model_runtime import make_status_printer


MODEL_NAME = "gemma4-tp"
MODEL_PATH = str(Path(__file__).resolve().parents[6] / "models" / "gemma-4-31B-it")
MODEL_DTYPE_REQUESTED = "auto"
MODEL_TP_PLAN_REQUESTED = "auto"
MODEL_DEVICE_PLACEMENT_REQUESTED = "transformers_tensor_parallel"
ERROR_FACTORY = InferenceErrorFactory(MODEL_NAME, MODEL_PATH)
MODEL_DIR = Path(__file__).resolve().parent
LOG_DIR = MODEL_DIR / "log"
DEFAULT_ATTN_IMPLEMENTATION = os.environ.get("GEMMA4_TP_ATTN_IMPLEMENTATION", "").strip()
DEFAULT_DISABLE_CACHE = os.environ.get("GEMMA4_TP_DISABLE_CACHE", "1").lower() not in {
    "0",
    "false",
    "no",
}

_processor = None
_model = None
_model_load_seconds: float | None = None
_attn_implementation = DEFAULT_ATTN_IMPLEMENTATION
_disable_cache = DEFAULT_DISABLE_CACHE

_base_print_status = make_status_printer(MODEL_NAME)


class GemmaTensorParallelError(RuntimeError):
    def __init__(self, message: str, details: dict[str, object]) -> None:
        super().__init__(message)
        self.error_details = details


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def requested_tensor_parallel_nproc() -> tuple[str, int]:
    requested = os.environ.get("GEMMA4_TP_NPROC")
    try:
        value = int(requested)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "GEMMA4_TP_NPROC must be a positive integer"
        ) from exc
    if value <= 0:
        raise RuntimeError("GEMMA4_TP_NPROC must be a positive integer")
    return requested, value


def is_main_process() -> bool:
    return rank() == 0


def print_status(message: str) -> None:
    if is_main_process():
        _base_print_status(message)


def distributed_barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def destroy_process_group() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def cleanup_cuda_memory() -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def load_model():
    global _processor, _model, _model_load_seconds
    if _processor is not None and _model is not None:
        print_status("using already loaded tensor-parallel model")
        return _processor, _model, _model_load_seconds or 0.0, "reused"

    print_status(
        "loading tensor-parallel model "
        f"world_size={world_size()} disable_cache={_disable_cache}"
    )
    cleanup_start = perf_counter()
    cleanup_cuda_memory()
    cleanup_seconds = perf_counter() - cleanup_start
    print_status(f"initial CUDA memory cleanup finished in {cleanup_seconds:.3f}s")

    start = perf_counter()
    if _processor is None:
        _processor = AutoProcessor.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
        )

    load_kwargs = {
        "dtype": MODEL_DTYPE_REQUESTED,
        "tp_plan": MODEL_TP_PLAN_REQUESTED,
        "trust_remote_code": True,
    }
    if _attn_implementation:
        load_kwargs["attn_implementation"] = _attn_implementation
        print_status(f"using attention implementation {_attn_implementation}")

    _model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **load_kwargs)
    _model.eval()
    _model_load_seconds = perf_counter() - start
    print_status(f"tensor-parallel model loaded in {_model_load_seconds:.3f}s")
    return _processor, _model, _model_load_seconds or 0.0, "newly_loaded"


def make_generation_kwargs(
    config: GenerationConfig,
    *,
    disable_cache: bool = False,
) -> dict[str, object]:
    generation_kwargs: dict[str, object] = {
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.temperature > 0.0,
        "top_p": config.top_p,
        "top_k": config.top_k,
    }
    if config.temperature > 0.0:
        generation_kwargs["temperature"] = config.temperature
    if disable_cache:
        generation_kwargs["use_cache"] = False
    return generation_kwargs


def build_inputs(processor, model, prompt_text: str):
    return processor(text=prompt_text, return_tensors="pt").to(model.device)


def generate_response(processor, model, prompt_text: str, config: GenerationConfig):
    inputs = build_inputs(processor, model, prompt_text)
    generation_kwargs = make_generation_kwargs(config, disable_cache=_disable_cache)
    print_status(
        "generating with tensor parallel "
        f"max_new_tokens={config.max_new_tokens} "
        f"temperature={config.temperature} top_p={config.top_p} top_k={config.top_k} "
        f"use_cache={generation_kwargs.get('use_cache', True)}"
    )
    generation_start = perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)
    generation_seconds = perf_counter() - generation_start
    print_status(f"generation finished in {generation_seconds:.3f}s")
    return inputs, generated_ids, generation_seconds


def tensor_parallel_error(
    operation: str,
    exc: Exception,
    model: object | None = None,
    load_seconds: float | None = None,
    *,
    load_outcome: str = "success",
    model_load_state: str | None = None,
    generation_seconds: float | None = None,
) -> GemmaTensorParallelError:
    load_attempts: list[dict[str, object]] = []
    if model is not None:
        config_object = getattr(model, "config", None)
        raw_plan = getattr(model, "_tp_plan", None)
        resolved_plan = (
            {str(name): str(style) for name, style in raw_plan.items()}
            if isinstance(raw_plan, dict)
            else None
        )
        attempt = {
            "backend": "transformers_tp",
            "outcome": load_outcome,
            "model_load_state": model_load_state,
            "load_seconds": load_seconds,
            "dtype_requested": MODEL_DTYPE_REQUESTED,
            "resolved_dtype": str(getattr(model, "dtype", None)),
            "attn_implementation_requested": _attn_implementation or None,
            "resolved_attn_implementation": getattr(
                config_object, "_attn_implementation", None
            ),
            "use_cache": not _disable_cache,
            "device_placement_requested": MODEL_DEVICE_PLACEMENT_REQUESTED,
            "tp_plan_requested": MODEL_TP_PLAN_REQUESTED,
            "resolved_tp_plan": resolved_plan,
            "resolved_local_device": str(getattr(model, "device", None)),
            "tensor_parallel_world_size": world_size(),
        }
        if load_outcome == "error":
            attempt.update(
                {"error_type": type(exc).__name__, "error": str(exc)}
            )
        load_attempts.append(attempt)
    elif operation == "load_tensor_parallel_model":
        load_attempts.append(
            {
                "backend": "transformers_tp",
                "outcome": "error",
                "model_load_state": "load_failed",
                "load_seconds": load_seconds,
                "dtype_requested": MODEL_DTYPE_REQUESTED,
                "attn_implementation_requested": _attn_implementation or None,
                "use_cache": not _disable_cache,
                "device_placement_requested": MODEL_DEVICE_PLACEMENT_REQUESTED,
                "tp_plan_requested": MODEL_TP_PLAN_REQUESTED,
                "tensor_parallel_world_size": world_size(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
    details = {
        "gemma_oom_recovery": {
            "trigger": (
                "cuda_oom" if isinstance(exc, torch.OutOfMemoryError) else None
            ),
            "auto_offload_retry_enabled": False,
            "offload_candidates": [],
            "offload_attempted_gpu_memory": [],
            "load_attempts": load_attempts,
            "tp_fallback_enabled": False,
            "tp_nproc_requested": os.environ.get("GEMMA4_TP_NPROC"),
            "tp_fallback_used": False,
        },
        "failed_operation": operation,
        "dtype_requested": MODEL_DTYPE_REQUESTED,
        "device_placement_requested": MODEL_DEVICE_PLACEMENT_REQUESTED,
        "tp_plan_requested": MODEL_TP_PLAN_REQUESTED,
        "underlying_error_type": type(exc).__name__,
        "underlying_error": str(exc),
    }
    if generation_seconds is not None:
        details["generation_seconds"] = generation_seconds
    return GemmaTensorParallelError(
        "Gemma tensor-parallel inference failed",
        details,
    )


def _infer_tensor_parallel(
    prompt: Prompt,
    config: GenerationConfig,
) -> InferenceResult:
    load_start = perf_counter()
    try:
        processor, model, load_seconds, model_load_state = load_model()
    except Exception as exc:
        raise tensor_parallel_error(
            "load_tensor_parallel_model",
            exc,
            load_seconds=perf_counter() - load_start,
        ) from exc
    messages = prompt.to_messages()
    print_status(f"formatting prompt with {len(messages)} messages")
    try:
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception as exc:
        raise tensor_parallel_error(
            "format_tensor_parallel_prompt",
            exc,
            model,
            load_seconds,
            model_load_state=model_load_state,
        ) from exc
    try:
        inputs, generated_ids, generation_seconds = generate_response(
            processor,
            model,
            prompt_text,
            config,
        )
    except Exception as exc:
        raise tensor_parallel_error(
            "generate_tensor_parallel_response",
            exc,
            model,
            load_seconds,
            model_load_state=model_load_state,
        ) from exc

    try:
        input_token_count = inputs["input_ids"].shape[-1]
        output_ids = generated_ids[0][input_token_count:]
        response = processor.decode(output_ids, skip_special_tokens=False)
        parsed_response = processor.parse_response(response)
        if not isinstance(parsed_response, dict) or not isinstance(
            parsed_response.get("content"), str
        ):
            raise ValueError("Gemma processor parse_response must return string content")
        response = parsed_response["content"]
    except Exception as exc:
        raise tensor_parallel_error(
            "decode_tensor_parallel_response",
            exc,
            model,
            load_seconds,
            model_load_state=model_load_state,
            generation_seconds=generation_seconds,
        ) from exc
    try:
        resolved_tp_plan = getattr(model, "_tp_plan", None)
        if not isinstance(resolved_tp_plan, dict):
            raise RuntimeError("tensor-parallel model does not expose its resolved _tp_plan")
        requested_nproc, requested_nproc_value = requested_tensor_parallel_nproc()
        actual_world_size = world_size()
        if requested_nproc_value != actual_world_size:
            raise RuntimeError("GEMMA4_TP_NPROC must equal WORLD_SIZE")
        config_object = getattr(model, "config", None)
        resolved_attention = getattr(config_object, "_attn_implementation", None)
        if not isinstance(resolved_attention, str) or not resolved_attention:
            raise RuntimeError(
                "tensor-parallel model does not expose config._attn_implementation"
            )
        resolved_device = getattr(model, "device", None)
        if resolved_device is None:
            raise RuntimeError("tensor-parallel model does not expose its local device")
        resolved_dtype = getattr(model, "dtype", None)
        if resolved_dtype is None or not str(resolved_dtype):
            raise RuntimeError("tensor-parallel model does not expose its resolved dtype")
    except Exception as exc:
        raise tensor_parallel_error(
            "collect_tensor_parallel_runtime_provenance",
            exc,
            model,
            load_seconds,
            load_outcome="error",
            model_load_state=model_load_state,
            generation_seconds=generation_seconds,
        ) from exc
    resolved_plan = {
        str(name): str(style) for name, style in resolved_tp_plan.items()
    }
    recovery = {
        "trigger": None,
        "auto_offload_retry_enabled": False,
        "offload_candidates": [],
        "offload_attempted_gpu_memory": [],
        "load_attempts": [
            {
                "backend": "transformers_tp",
                "outcome": "success",
                "model_load_state": model_load_state,
                "load_seconds": load_seconds,
                "dtype_requested": MODEL_DTYPE_REQUESTED,
                "resolved_dtype": str(resolved_dtype),
                "attn_implementation_requested": _attn_implementation or None,
                "resolved_attn_implementation": resolved_attention,
                "use_cache": not _disable_cache,
                "device_placement_requested": MODEL_DEVICE_PLACEMENT_REQUESTED,
                "tp_plan_requested": MODEL_TP_PLAN_REQUESTED,
                "resolved_tp_plan": resolved_plan,
                "resolved_local_device": str(resolved_device),
                "tensor_parallel_world_size": actual_world_size,
            }
        ],
        "tp_fallback_enabled": False,
        "tp_nproc_requested": requested_nproc,
        "tp_fallback_used": False,
    }

    return InferenceResult(
        text=response,
        model_name=MODEL_NAME,
        model_path=MODEL_PATH,
        prompt=prompt,
        generation_config=config,
        metadata={
            "input_tokens": int(input_token_count),
            "output_tokens": int(output_ids.shape[-1]),
            "total_tokens": int(generated_ids.shape[-1]),
            "load_seconds": load_seconds,
            "generation_seconds": generation_seconds,
            "backend": "transformers_tp",
            "model_load_state": model_load_state,
            "tp_nproc_requested": requested_nproc,
            "tensor_parallel_world_size": actual_world_size,
            "rank": rank(),
            "resolved_local_device": str(resolved_device),
            "use_cache": not _disable_cache,
            "attn_implementation_requested": _attn_implementation or None,
            "resolved_attn_implementation": resolved_attention,
            "dtype_requested": MODEL_DTYPE_REQUESTED,
            "resolved_dtype": str(resolved_dtype),
            "device_placement_requested": MODEL_DEVICE_PLACEMENT_REQUESTED,
            "tp_plan_requested": MODEL_TP_PLAN_REQUESTED,
            "resolved_tp_plan": resolved_plan,
            "gemma_oom_recovery": recovery,
        },
    )


def infer(
    prompt: Prompt,
    config: GenerationConfig,
) -> InferenceResult:
    try:
        return _infer_tensor_parallel(prompt, config)
    except GemmaTensorParallelError:
        raise
    except Exception as exc:
        raise tensor_parallel_error(
            "run_tensor_parallel_inference", exc, _model, _model_load_seconds
        ) from exc


ARTIFACTS = InferenceArtifacts(
    model_name=MODEL_NAME,
    model_path=MODEL_PATH,
    model_dir=MODEL_DIR,
    log_dir=LOG_DIR,
    print_status=print_status,
)


def infer_from_payload(payload: dict) -> InferenceResult:
    prompt, generation_config = inference_request(payload)
    return infer(prompt, generation_config)


def result_payload(result: InferenceResult, input_payload: dict) -> dict[str, object]:
    if input_payload.get("internal_fallback") is True:
        return result.to_dict()
    return legacy_result_payload(result, input_payload)


def write_result(result: InferenceResult, output_path: Path | None, input_payload: dict) -> Path | None:
    if not is_main_process():
        return output_path
    payload = result_payload(result, input_payload)
    return ARTIFACTS.write_payload(payload, output_path)


def save_timing_log(
    input_path: Path | None,
    output_path: Path | None,
    result: InferenceResult,
    duration_seconds: float,
    input_payload: dict[str, object],
    record_index: int,
) -> Path | None:
    if not is_main_process():
        return None
    return ARTIFACTS.save_timing_log(
        input_path,
        output_path,
        result,
        duration_seconds,
        input_payload,
        record_index,
    )


def resolve_output_path(args: Namespace) -> Path | None:
    output_root = ARTIFACTS.resolve_output_root(args.output_root)
    return ARTIFACTS.resolve_output_path(args.output, output_root)


def initialize_output(output_path: Path | None) -> None:
    if is_main_process():
        ARTIFACTS.initialize_output(output_path)
    distributed_barrier()


def load_payloads(
    input_path: Path | None, jsonl: bool
) -> list[tuple[int, dict[str, object] | None, Exception | None]]:
    if input_path is None:
        if sys.stdin.isatty():
            raise SystemExit("No --input specified and stdin is empty. Pass --input or pipe JSON.")
        if jsonl:
            lines = list(sys.stdin)
        else:
            lines = [sys.stdin.read()]
    elif jsonl:
        lines = input_path.read_text(encoding="utf-8").splitlines()
    else:
        lines = [input_path.read_text(encoding="utf-8")]

    records: list[tuple[int, dict[str, object] | None, Exception | None]] = []
    record_index = 0
    for line in lines:
        if not line.strip():
            continue
        record_index += 1
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("tensor-parallel inference row must be an object")
            records.append((record_index, value, None))
        except Exception as exc:
            records.append((record_index, None, exc))
    return records


def add_cli_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--disable-cache",
        action="store_true",
        default=DEFAULT_DISABLE_CACHE,
        help="Disable generation KV cache. Default: GEMMA4_TP_DISABLE_CACHE or enabled.",
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        help="Optional Transformers attention implementation. Default: GEMMA4_TP_ATTN_IMPLEMENTATION or empty.",
    )


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Run gemma4 inference with Transformers tensor parallelism."
    )
    parser.add_argument("--input", type=Path, help="Path to an input JSON file.")
    parser.add_argument("--jsonl", action="store_true", help="Read one request JSON per line.")
    parser.add_argument("--output", type=Path, help="Write InferenceResult JSONL.")
    parser.add_argument("--output-root", type=Path, help="Directory for --output files. Default: log.")
    add_cli_arguments(parser)
    args = parser.parse_args()
    return args


def validate_args(args: Namespace) -> None:
    global _attn_implementation, _disable_cache
    _attn_implementation = args.attn_implementation.strip()
    _disable_cache = args.disable_cache
    requested_nproc, requested_nproc_value = requested_tensor_parallel_nproc()
    actual_world_size = world_size()
    if actual_world_size <= 1:
        raise RuntimeError("WORLD_SIZE must be greater than 1 for tensor parallel inference")
    if requested_nproc_value != actual_world_size:
        raise RuntimeError(
            "GEMMA4_TP_NPROC must equal WORLD_SIZE "
            f"(requested={requested_nproc}, actual={actual_world_size})"
        )


def main() -> int:
    try:
        args = parse_args()
        validate_args(args)
        output_path = resolve_output_path(args)
        try:
            payloads = load_payloads(args.input, args.jsonl)
        except (OSError, UnicodeError) as exc:
            error = ERROR_FACTORY.record(
                None,
                exc,
                operation=(
                    "read_jsonl_input" if args.jsonl else "read_single_input"
                ),
                category="input_read_error",
            )
            if is_main_process():
                ARTIFACTS.write_errors(output_path, [error])
            distributed_barrier()
            return 1
        initialize_output(output_path)
        errors: list[dict[str, object]] = []

        input_path = args.input
        for record_index, payload, input_error in payloads:
            print_status(f"processing record {record_index}")
            if input_error is not None:
                errors.append(
                    ERROR_FACTORY.record(
                        None,
                        input_error,
                        operation="parse_jsonl_record" if args.jsonl else "parse_single_record",
                        category="input_record_error",
                        record_index=record_index,
                    )
                )
                continue
            assert payload is not None
            internal_fallback = payload.get("internal_fallback") is True
            if not internal_fallback:
                try:
                    payload = normalize_prompt_record(payload)
                    task = validate_task(payload.get("task"))
                except Exception as exc:
                    errors.append(
                        ERROR_FACTORY.record(
                            payload,
                            exc,
                            operation="validate_prompt_record",
                            category="input_record_error",
                            record_index=record_index,
                        )
                    )
                    continue
            else:
                task = payload.get("task")
            start = perf_counter()
            try:
                result = infer_from_payload(payload)
            except Exception as exc:
                errors.append(
                    ERROR_FACTORY.inference(payload, exc, record_index=record_index)
                )
                continue
            duration = perf_counter() - start
            try:
                validate_inference_result(
                    result,
                    payload,
                    MODEL_NAME,
                    MODEL_PATH,
                )
                output = result_payload(result, payload)
            except Exception as exc:
                errors.append(
                    ERROR_FACTORY.record(
                        payload,
                        exc,
                        operation="validate_inference_result",
                        category="result_validation_error",
                        record_index=record_index,
                    )
                )
                continue
            if isinstance(task, str) and not valid_result(output, task):
                errors.append(
                    ERROR_FACTORY.invalid_result(
                        payload, task, result.text, record_index=record_index
                    )
                )
                if not internal_fallback:
                    try:
                        save_timing_log(
                            input_path,
                            output_path,
                            result,
                            duration,
                            payload,
                            record_index,
                        )
                    except Exception as exc:
                        errors.append(
                            ERROR_FACTORY.record(
                                payload,
                                exc,
                                operation="write_timing_log",
                                category="artifact_write_error",
                                record_index=record_index,
                            )
                        )
                continue
            timing_log_path = None
            if not internal_fallback:
                try:
                    timing_log_path = save_timing_log(
                        input_path,
                        output_path,
                        result,
                        duration,
                        payload,
                        record_index,
                    )
                except Exception as exc:
                    errors.append(
                        ERROR_FACTORY.record(
                            payload,
                            exc,
                            operation="write_timing_log",
                            category="artifact_write_error",
                            record_index=record_index,
                        )
                    )
                    continue
            try:
                result_output_path = write_result(result, output_path, payload)
            except Exception as exc:
                errors.append(
                    ERROR_FACTORY.record(
                        payload,
                        exc,
                        operation="write_inference_result",
                        category="artifact_write_error",
                        record_index=record_index,
                    )
                )
                continue
            if is_main_process():
                print_status(f"finished record {record_index} in {duration:.3f}s")
                if result_output_path is not None:
                    print_status(f"wrote output JSONL: {result_output_path}")
                if timing_log_path is not None:
                    print_status(f"wrote timing log: {timing_log_path}")
        if is_main_process():
            ARTIFACTS.write_errors(output_path, errors)
        distributed_barrier()
        return 1 if errors else 0
    finally:
        destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
