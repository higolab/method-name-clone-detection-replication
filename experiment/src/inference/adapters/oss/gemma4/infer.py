from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from inference.adapters.oss.qwen3_6.cuda_transfer import install_cpu_staged_cuda_transfer

from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from inference.adapters.runtime.runner import InferenceRunner
from inference.adapters.runtime.model_runtime import (
    make_status_printer,
    resolved_model_runtime,
)


MODEL_NAME = "gemma4"
MODEL_PATH = str(Path(__file__).resolve().parents[6] / "models" / "gemma-4-31B-it")
MODEL_DTYPE_REQUESTED = "auto"
MODEL_DEVICE_MAP_REQUESTED = "auto"
MODEL_DIR = Path(__file__).resolve().parent
LOG_DIR = MODEL_DIR / "log"
DEFAULT_CUDA_CLEANUP_INTERVAL = 50
DEFAULT_OFFLOAD_FOLDER = Path(os.environ.get("GEMMA4_OFFLOAD_FOLDER", "/tmp/gemma4_offload"))
DEFAULT_OFFLOAD_GPU_MEMORY = os.environ.get("GEMMA4_OFFLOAD_GPU_MEMORY", "8GiB")
DEFAULT_OFFLOAD_RETRY_GPU_MEMORY = [
    value.strip()
    for value in os.environ.get("GEMMA4_OFFLOAD_RETRY_GPU_MEMORY", "").split(",")
    if value.strip()
]
DEFAULT_OFFLOAD_CPU_MEMORY = os.environ.get("GEMMA4_OFFLOAD_CPU_MEMORY", "64GiB")
DEFAULT_ATTN_IMPLEMENTATION = os.environ.get("GEMMA4_ATTN_IMPLEMENTATION", "").strip()
DEFAULT_TP_OOM_FALLBACK = os.environ.get("GEMMA4_TP_OOM_FALLBACK", "1").lower() not in {
    "0",
    "false",
    "no",
}
DEFAULT_TP_NPROC = os.environ.get("GEMMA4_TP_NPROC", "4").strip()
DEFAULT_AUTO_OFFLOAD_RETRY = os.environ.get("GEMMA4_AUTO_OFFLOAD_RETRY", "1").lower() not in {
    "0",
    "false",
    "no",
}
DEFAULT_ALWAYS_OFFLOAD = os.environ.get("GEMMA4_ALWAYS_OFFLOAD", "0").lower() in {
    "1",
    "true",
    "yes",
}

_processor = None
_model = None
_model_load_seconds: float | None = None
_model_uses_offload = False
_model_attn_implementation: str | None = None
_model_offload_folder: str | None = None
_model_offload_gpu_memory: str | None = None
_model_offload_cpu_memory: str | None = None
_auto_offload_retry = DEFAULT_AUTO_OFFLOAD_RETRY
_always_offload = DEFAULT_ALWAYS_OFFLOAD
_offload_folder = DEFAULT_OFFLOAD_FOLDER
_offload_gpu_memory = DEFAULT_OFFLOAD_GPU_MEMORY
_offload_retry_gpu_memory = DEFAULT_OFFLOAD_RETRY_GPU_MEMORY
_offload_cpu_memory = DEFAULT_OFFLOAD_CPU_MEMORY
_attn_implementation = DEFAULT_ATTN_IMPLEMENTATION
_tp_oom_fallback = DEFAULT_TP_OOM_FALLBACK
_tp_nproc = DEFAULT_TP_NPROC

install_cpu_staged_cuda_transfer()


print_status = make_status_printer(MODEL_NAME)


class GemmaRecoveryError(RuntimeError):
    def __init__(self, message: str, details: dict[str, object]) -> None:
        super().__init__(message)
        self.error_details = details


@dataclass(frozen=True)
class GemmaModelLoad:
    processor: object
    model: object
    load_seconds: float
    model_load_state: str
    offload_used: bool
    offload_folder: str | None
    offload_gpu_memory: str | None
    offload_cpu_memory: str | None
    attn_implementation_requested: str | None


def cleanup_cuda_memory() -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def maybe_cleanup_cuda_memory(record_index: int, cleanup_interval: int) -> None:
    if cleanup_interval <= 0 or record_index % cleanup_interval != 0:
        return
    print_status(f"cleaning CUDA memory after record {record_index}")
    cleanup_start = perf_counter()
    cleanup_cuda_memory()
    cleanup_seconds = perf_counter() - cleanup_start
    print_status(f"CUDA memory cleanup finished in {cleanup_seconds:.3f}s")


def offload_max_memory(gpu_memory_limit: str, cpu_memory_limit: str) -> dict[int | str, str]:
    max_memory: dict[int | str, str] = {}
    if gpu_memory_limit and torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            max_memory[device_index] = gpu_memory_limit
    if cpu_memory_limit:
        max_memory["cpu"] = cpu_memory_limit
    return max_memory


def offload_gpu_memory_candidates() -> list[str]:
    candidates: list[str] = []
    for candidate in [_offload_gpu_memory, *_offload_retry_gpu_memory]:
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def unload_model() -> None:
    global _model, _model_load_seconds, _model_uses_offload, _model_attn_implementation
    global _model_offload_folder, _model_offload_gpu_memory, _model_offload_cpu_memory
    _model = None
    _model_load_seconds = None
    _model_uses_offload = False
    _model_attn_implementation = None
    _model_offload_folder = None
    _model_offload_gpu_memory = None
    _model_offload_cpu_memory = None
    cleanup_cuda_memory()


def load_model(
    *,
    use_offload: bool = False,
    offload_folder: str | Path | None = None,
    gpu_memory_limit: str | None = None,
    cpu_memory_limit: str | None = None,
):
    global _processor, _model, _model_load_seconds, _model_uses_offload, _model_attn_implementation
    global _model_offload_folder, _model_offload_gpu_memory, _model_offload_cpu_memory
    requested_attn_implementation = _attn_implementation or None
    resolved_offload_folder = (
        str(Path(offload_folder or _offload_folder)) if use_offload else None
    )
    resolved_offload_gpu_memory = (
        gpu_memory_limit if gpu_memory_limit is not None else _offload_gpu_memory
    ) if use_offload else None
    resolved_offload_cpu_memory = (
        cpu_memory_limit if cpu_memory_limit is not None else _offload_cpu_memory
    ) if use_offload else None
    same_loaded_model = (
        _processor is not None
        and _model is not None
        and _model_uses_offload == use_offload
        and _model_attn_implementation == requested_attn_implementation
        and _model_offload_folder == resolved_offload_folder
        and _model_offload_gpu_memory == resolved_offload_gpu_memory
        and _model_offload_cpu_memory == resolved_offload_cpu_memory
    )
    if same_loaded_model:
        print_status("using already loaded model")
        return GemmaModelLoad(
            processor=_processor,
            model=_model,
            load_seconds=_model_load_seconds or 0.0,
            model_load_state="reused",
            offload_used=_model_uses_offload,
            offload_folder=_model_offload_folder,
            offload_gpu_memory=_model_offload_gpu_memory,
            offload_cpu_memory=_model_offload_cpu_memory,
            attn_implementation_requested=_model_attn_implementation,
        )

    if _model is not None:
        print_status("unloading model before changing load settings")
        unload_model()

    if _processor is None or _model is None:
        print_status("cleaning CUDA memory before model load")
        cleanup_start = perf_counter()
        cleanup_cuda_memory()
        cleanup_seconds = perf_counter() - cleanup_start
        print_status(f"initial CUDA memory cleanup finished in {cleanup_seconds:.3f}s")
        print_status(f"loading processor from {MODEL_PATH}")
        start = perf_counter()
        if _processor is None:
            _processor = AutoProcessor.from_pretrained(
                MODEL_PATH,
                trust_remote_code=True,
            )

        load_kwargs = {
            "dtype": MODEL_DTYPE_REQUESTED,
            "device_map": MODEL_DEVICE_MAP_REQUESTED,
            "trust_remote_code": True,
        }
        if requested_attn_implementation:
            load_kwargs["attn_implementation"] = requested_attn_implementation
        if use_offload:
            folder = Path(resolved_offload_folder)
            folder.mkdir(parents=True, exist_ok=True)
            max_memory = offload_max_memory(
                resolved_offload_gpu_memory,
                resolved_offload_cpu_memory,
            )
            load_kwargs.update(
                {
                    "offload_folder": str(folder),
                    "offload_state_dict": True,
                }
            )
            if max_memory:
                load_kwargs["max_memory"] = max_memory
            print_status(
                "loading model weights with offload "
                f"folder={folder} gpu_memory={resolved_offload_gpu_memory} "
                f"cpu_memory={resolved_offload_cpu_memory}"
            )
        else:
            print_status("loading model weights")
        if requested_attn_implementation:
            print_status(f"using attention implementation {requested_attn_implementation}")

        _model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **load_kwargs)
        _model.eval()
        _model_uses_offload = use_offload
        _model_attn_implementation = requested_attn_implementation
        _model_offload_folder = resolved_offload_folder
        _model_offload_gpu_memory = resolved_offload_gpu_memory
        _model_offload_cpu_memory = resolved_offload_cpu_memory
        _model_load_seconds = perf_counter() - start
        print_status(f"model loaded in {_model_load_seconds:.3f}s")
    return GemmaModelLoad(
        processor=_processor,
        model=_model,
        load_seconds=_model_load_seconds or 0.0,
        model_load_state="newly_loaded",
        offload_used=_model_uses_offload,
        offload_folder=_model_offload_folder,
        offload_gpu_memory=_model_offload_gpu_memory,
        offload_cpu_memory=_model_offload_cpu_memory,
        attn_implementation_requested=_model_attn_implementation,
    )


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
    generation_kwargs = make_generation_kwargs(config, disable_cache=_model_uses_offload)
    print_status(
        "generating "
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


def run_tensor_parallel_fallback(
    prompt: Prompt,
    config: GenerationConfig,
    recovery: dict[str, object],
) -> InferenceResult:
    print_status("running tensor-parallel fallback for CUDA OOM")
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="gemma4_tp_fallback_") as tmpdir_name:
        tmpdir = Path(tmpdir_name)
        input_path = tmpdir / "input.jsonl"
        output_name = "output.jsonl"
        output_path = tmpdir / output_name
        payload = {
            "prompt": prompt.to_dict(),
            "generation_config": config.to_dict(),
            "internal_fallback": True,
        }
        with input_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            f.write("\n")

        env = os.environ.copy()
        if _tp_nproc:
            env["GEMMA4_TP_NPROC"] = _tp_nproc
        experiment_src = str(MODEL_DIR.parents[3])
        current_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{experiment_src}{os.pathsep}{current_pythonpath}"
            if current_pythonpath
            else experiment_src
        )
        command = [
            str(Path(sys.executable).with_name("torchrun")),
            "--standalone",
            "--nproc-per-node",
            _tp_nproc,
            str(MODEL_DIR / "infer_tp.py"),
            "--jsonl",
            "--input",
            str(input_path),
            "--output-root",
            str(tmpdir),
            "--output",
            output_name,
        ]
        try:
            subprocess.run(command, cwd=MODEL_DIR, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            error_path = output_path.with_name(f"{output_path.stem}.errors.jsonl")
            tp_errors: list[object] = []
            if error_path.is_file():
                try:
                    tp_errors = [
                        json.loads(line)
                        for line in error_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                except (OSError, ValueError) as error_artifact_exc:
                    tp_errors = [{
                        "operation": "read_tensor_parallel_error_artifact",
                        "error_type": type(error_artifact_exc).__name__,
                        "error": str(error_artifact_exc),
                    }]
            raise GemmaRecoveryError(
                f"tensor-parallel fallback failed with exit code {exc.returncode}",
                {
                    "gemma_oom_recovery": recovery,
                    "tp_command": command,
                    "tp_exit_code": exc.returncode,
                    "tp_errors": tp_errors,
                },
            ) from exc
        except OSError as exc:
            raise GemmaRecoveryError(
                "tensor-parallel fallback could not be launched",
                {
                    "gemma_oom_recovery": recovery,
                    "tp_command": command,
                    "failed_operation": "launch_tensor_parallel_fallback",
                    "underlying_error_type": type(exc).__name__,
                    "underlying_error": str(exc),
                },
            ) from exc

        try:
            rows = [
                InferenceResult.from_dict(json.loads(line))
                for line in output_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if len(rows) != 1:
                raise ValueError(
                    "tensor-parallel fallback must write exactly one result; "
                    f"wrote {len(rows)}"
                )
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            raise GemmaRecoveryError(
                "tensor-parallel fallback wrote an invalid result artifact",
                {
                    "gemma_oom_recovery": recovery,
                    "tp_command": command,
                    "tp_exit_code": 0,
                    "tp_output_error_type": type(exc).__name__,
                    "tp_output_error": str(exc),
                },
            ) from exc
        result = rows[0]
        if result.model_name != f"{MODEL_NAME}-tp":
            raise GemmaRecoveryError(
                "tensor-parallel fallback returned a different backend model",
                {"gemma_oom_recovery": recovery, "tp_model_name": result.model_name},
            )
        if result.model_path != MODEL_PATH:
            raise GemmaRecoveryError(
                "tensor-parallel fallback returned a different model path",
                {"gemma_oom_recovery": recovery, "tp_model_path": result.model_path},
            )
        if result.prompt.to_dict() != prompt.to_dict():
            raise GemmaRecoveryError(
                "tensor-parallel fallback returned a different prompt",
                {"gemma_oom_recovery": recovery},
            )
        if result.generation_config.to_dict() != config.to_dict():
            raise GemmaRecoveryError(
                "tensor-parallel fallback returned a different generation config",
                {"gemma_oom_recovery": recovery},
            )
        if not isinstance(result.metadata, dict):
            raise GemmaRecoveryError(
                "tensor-parallel fallback returned invalid metadata",
                {
                    "gemma_oom_recovery": recovery,
                    "tp_output_error_type": "TypeError",
                    "tp_output_error": "metadata must be an object",
                },
            )
        metadata = dict(result.metadata)
        tp_recovery = metadata.get("gemma_oom_recovery")
        if not isinstance(tp_recovery, dict):
            raise GemmaRecoveryError(
                "tensor-parallel fallback omitted its recovery provenance",
                {"gemma_oom_recovery": recovery},
            )
        tp_load_attempts = tp_recovery.get("load_attempts")
        if not isinstance(tp_load_attempts, list):
            raise GemmaRecoveryError(
                "tensor-parallel fallback omitted its load attempts",
                {"gemma_oom_recovery": recovery},
            )
        previous_load_attempts = recovery.get("load_attempts")
        if not isinstance(previous_load_attempts, list):
            raise GemmaRecoveryError(
                "tensor-parallel fallback received invalid recovery provenance",
                {"gemma_oom_recovery": recovery},
            )
        combined_recovery = {
            **recovery,
            "load_attempts": [*previous_load_attempts, *tp_load_attempts],
            "tp_nproc_requested": tp_recovery.get("tp_nproc_requested"),
            "tp_fallback_used": True,
        }
        metadata.update(
            {
                "backend_model_name": result.model_name,
                "tp_fallback_used": True,
                "tp_fallback_reason": "cuda_oom",
                "tp_fallback_seconds": perf_counter() - start,
                "fallback_from_model": MODEL_NAME,
                "gemma_oom_recovery": combined_recovery,
            }
        )
        return InferenceResult(
            text=result.text,
            model_name=MODEL_NAME,
            model_path=result.model_path,
            prompt=result.prompt,
            generation_config=result.generation_config,
            metadata=metadata,
        )


def infer(
    prompt: Prompt,
    config: GenerationConfig,
) -> InferenceResult:
    attempted_offload_gpu_memory: list[str] = []
    load_attempts: list[dict[str, object]] = []
    oom_retry = False
    if _always_offload:
        attempted_offload_gpu_memory.append(_offload_gpu_memory)
    load_start = perf_counter()
    try:
        model_load = load_model(use_offload=_always_offload)
        processor = model_load.processor
        model = model_load.model
        load_seconds = model_load.load_seconds
    except torch.OutOfMemoryError as exc:
        initial_gpu_memory = _offload_gpu_memory if _always_offload else None
        load_attempts.append(
            _failed_load_attempt(
                _always_offload,
                initial_gpu_memory,
                perf_counter() - load_start,
                exc,
            )
        )
        if _auto_offload_retry:
            last_oom = exc
            for gpu_memory in offload_gpu_memory_candidates():
                if gpu_memory in attempted_offload_gpu_memory:
                    continue
                attempted_offload_gpu_memory.append(gpu_memory)
                load_start = perf_counter()
                try:
                    model_load = load_model(
                        use_offload=True,
                        gpu_memory_limit=gpu_memory,
                    )
                    processor = model_load.processor
                    model = model_load.model
                    load_seconds = model_load.load_seconds
                except torch.OutOfMemoryError as retry_exc:
                    load_attempts.append(
                        _failed_load_attempt(
                            True,
                            gpu_memory,
                            perf_counter() - load_start,
                            retry_exc,
                        )
                    )
                    last_oom = retry_exc
                    continue
                except Exception as retry_exc:
                    load_attempts.append(
                        _failed_load_attempt(
                            True,
                            gpu_memory,
                            perf_counter() - load_start,
                            retry_exc,
                        )
                    )
                    raise GemmaRecoveryError(
                        "Gemma offload retry failed while loading the model",
                        {
                            "gemma_oom_recovery": _oom_recovery_record(
                                load_attempts,
                                attempted_offload_gpu_memory,
                                triggered=True,
                                tp_fallback_used=False,
                            ),
                            "failed_operation": "load_offload_retry_model",
                            "underlying_error_type": type(retry_exc).__name__,
                            "underlying_error": str(retry_exc),
                        },
                    ) from retry_exc
                _append_load_attempt(
                    load_attempts,
                    attempted_offload_gpu_memory,
                    model_load,
                    triggered=True,
                )
                oom_retry = True
                break
            else:
                recovery = _oom_recovery_record(
                    load_attempts,
                    attempted_offload_gpu_memory,
                    triggered=True,
                    tp_fallback_used=False,
                )
                if _tp_oom_fallback:
                    return run_tensor_parallel_fallback(prompt, config, recovery)
                raise GemmaRecoveryError(
                    "Gemma model loading failed with CUDA OOM after all declared retries",
                    {"gemma_oom_recovery": recovery, "failed_operation": "load_model"},
                ) from last_oom
        else:
            recovery = _oom_recovery_record(
                load_attempts,
                attempted_offload_gpu_memory,
                triggered=True,
                tp_fallback_used=False,
            )
            if _tp_oom_fallback:
                return run_tensor_parallel_fallback(prompt, config, recovery)
            raise GemmaRecoveryError(
                "Gemma model loading failed with CUDA OOM and retry is disabled",
                {"gemma_oom_recovery": recovery, "failed_operation": "load_model"},
            ) from exc
    except Exception as exc:
        load_attempts.append(
            _failed_load_attempt(
                _always_offload,
                _offload_gpu_memory if _always_offload else None,
                perf_counter() - load_start,
                exc,
            )
        )
        raise GemmaRecoveryError(
            "Gemma model loading failed",
            {
                "gemma_oom_recovery": _oom_recovery_record(
                    load_attempts,
                    attempted_offload_gpu_memory,
                    triggered=False,
                    tp_fallback_used=False,
                ),
                "failed_operation": "load_model",
                "dtype_requested": MODEL_DTYPE_REQUESTED,
                "device_map_requested": MODEL_DEVICE_MAP_REQUESTED,
                "underlying_error_type": type(exc).__name__,
                "underlying_error": str(exc),
            },
        ) from exc
    else:
        _append_load_attempt(
            load_attempts,
            attempted_offload_gpu_memory,
            model_load,
            triggered=False,
        )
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
        raise GemmaRecoveryError(
            "Gemma prompt formatting failed",
            {
                "gemma_oom_recovery": _oom_recovery_record(
                    load_attempts,
                    attempted_offload_gpu_memory,
                    triggered=oom_retry,
                    tp_fallback_used=False,
                ),
                "failed_operation": "format_prompt",
                "underlying_error_type": type(exc).__name__,
                "underlying_error": str(exc),
            },
        ) from exc

    offload_candidates = offload_gpu_memory_candidates()

    while True:
        try:
            inputs, generated_ids, generation_seconds = generate_response(
                processor,
                model,
                prompt_text,
                config,
            )
            break
        except torch.OutOfMemoryError as exc:
            if not _auto_offload_retry:
                if _tp_oom_fallback:
                    print_status("CUDA OOM during generation")
                    print_status("unloading model before tensor-parallel fallback")
                    model = None
                    unload_model()
                    return run_tensor_parallel_fallback(
                        prompt,
                        config,
                        _oom_recovery_record(
                            load_attempts,
                            attempted_offload_gpu_memory,
                            triggered=True,
                            tp_fallback_used=False,
                        ),
                    )
                raise GemmaRecoveryError(
                    "Gemma generation failed with CUDA OOM and offload retry is disabled",
                    {
                        "gemma_oom_recovery": _oom_recovery_record(
                            load_attempts,
                            attempted_offload_gpu_memory,
                            triggered=True,
                            tp_fallback_used=False,
                        )
                    },
                ) from exc

            last_oom = exc
            while True:
                next_gpu_memory = next(
                    (
                        candidate
                        for candidate in offload_candidates
                        if candidate not in attempted_offload_gpu_memory
                    ),
                    None,
                )
                if next_gpu_memory is None:
                    if _tp_oom_fallback:
                        print_status("CUDA OOM during generation")
                        print_status(
                            "offload retries exhausted; using tensor-parallel fallback"
                        )
                        model = None
                        unload_model()
                        return run_tensor_parallel_fallback(
                            prompt,
                            config,
                            _oom_recovery_record(
                                load_attempts,
                                attempted_offload_gpu_memory,
                                triggered=True,
                                tp_fallback_used=False,
                            ),
                        )
                    raise GemmaRecoveryError(
                        "Gemma generation failed with CUDA OOM after all offload retries",
                        {
                            "gemma_oom_recovery": _oom_recovery_record(
                                load_attempts,
                                attempted_offload_gpu_memory,
                                triggered=True,
                                tp_fallback_used=False,
                            )
                        },
                    ) from last_oom

                print_status("CUDA OOM during generation")
                print_status(
                    "unloading model and retrying with CPU/disk offload "
                    f"gpu_memory={next_gpu_memory}"
                )
                model = None
                unload_model()
                attempted_offload_gpu_memory.append(next_gpu_memory)
                load_start = perf_counter()
                try:
                    model_load = load_model(
                        use_offload=True,
                        gpu_memory_limit=next_gpu_memory,
                    )
                    processor = model_load.processor
                    model = model_load.model
                    load_seconds = model_load.load_seconds
                except torch.OutOfMemoryError as load_exc:
                    load_attempts.append(
                        _failed_load_attempt(
                            True,
                            next_gpu_memory,
                            perf_counter() - load_start,
                            load_exc,
                        )
                    )
                    last_oom = load_exc
                    continue
                except Exception as load_exc:
                    load_attempts.append(
                        _failed_load_attempt(
                            True,
                            next_gpu_memory,
                            perf_counter() - load_start,
                            load_exc,
                        )
                    )
                    raise GemmaRecoveryError(
                        "Gemma offload retry failed while loading the model",
                        {
                            "gemma_oom_recovery": _oom_recovery_record(
                                load_attempts,
                                attempted_offload_gpu_memory,
                                triggered=True,
                                tp_fallback_used=False,
                            ),
                            "failed_operation": "load_offload_retry_model",
                            "failed_offload_gpu_memory": next_gpu_memory,
                            "underlying_error_type": type(load_exc).__name__,
                            "underlying_error": str(load_exc),
                        },
                    ) from load_exc
                break
            _append_load_attempt(
                load_attempts,
                attempted_offload_gpu_memory,
                model_load,
                triggered=True,
            )
            oom_retry = True
            print_status("retrying generation with offload")
        except Exception as exc:
            raise GemmaRecoveryError(
                "Gemma generation failed",
                {
                    "gemma_oom_recovery": _oom_recovery_record(
                        load_attempts,
                        attempted_offload_gpu_memory,
                        triggered=oom_retry,
                        tp_fallback_used=False,
                    ),
                    "failed_operation": "generate_response",
                    "underlying_error_type": type(exc).__name__,
                    "underlying_error": str(exc),
                },
            ) from exc

    recovery = _oom_recovery_record(
        load_attempts,
        attempted_offload_gpu_memory,
        triggered=oom_retry,
        tp_fallback_used=False,
    )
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
        raise GemmaRecoveryError(
            "Gemma response decoding failed",
            {
                "gemma_oom_recovery": recovery,
                "failed_operation": "decode_response",
                "generation_seconds": generation_seconds,
                "underlying_error_type": type(exc).__name__,
                "underlying_error": str(exc),
            },
        ) from exc

    try:
        runtime_metadata = {
            "input_tokens": input_token_count,
            "output_tokens": int(output_ids.shape[-1]),
            "total_tokens": int(generated_ids.shape[-1]),
            "load_seconds": load_seconds,
            "generation_seconds": generation_seconds,
            "oom_retry": oom_retry,
            "model_load_state": model_load.model_load_state,
            "offload_used": model_load.offload_used,
            "offload_folder": model_load.offload_folder,
            "offload_gpu_memory": model_load.offload_gpu_memory,
            "offload_cpu_memory": model_load.offload_cpu_memory,
            "offload_attempted_gpu_memory": attempted_offload_gpu_memory,
            "attn_implementation_requested": model_load.attn_implementation_requested,
            "resolved_attn_implementation": _resolved_attention_implementation(model),
            "use_cache": not model_load.offload_used,
            "dtype_requested": MODEL_DTYPE_REQUESTED,
            "device_map_requested": MODEL_DEVICE_MAP_REQUESTED,
            "gemma_oom_recovery": recovery,
            **resolved_model_runtime(model),
        }
    except Exception as exc:
        raise GemmaRecoveryError(
            "Gemma runtime provenance collection failed",
            {
                "gemma_oom_recovery": recovery,
                "failed_operation": "collect_runtime_provenance",
                "generation_seconds": generation_seconds,
                "underlying_error_type": type(exc).__name__,
                "underlying_error": str(exc),
            },
        ) from exc

    return InferenceResult(
        text=response,
        model_name=MODEL_NAME,
        model_path=MODEL_PATH,
        prompt=prompt,
        generation_config=config,
        metadata=runtime_metadata,
    )


def _load_attempt(
    model_load: GemmaModelLoad,
) -> dict[str, object]:
    return {
        **_loaded_model_settings(model_load),
        "outcome": "success",
        "resolved_attn_implementation": _resolved_attention_implementation(
            model_load.model
        ),
        "use_cache": not model_load.offload_used,
        "load_seconds": model_load.load_seconds,
        **resolved_model_runtime(model_load.model),
    }


def _append_load_attempt(
    load_attempts: list[dict[str, object]],
    attempted_offload_gpu_memory: list[str],
    model_load: GemmaModelLoad,
    *,
    triggered: bool,
) -> None:
    try:
        attempt = _load_attempt(model_load)
    except Exception as exc:
        failed_attempt = _failed_load_attempt(
            model_load.offload_used,
            model_load.offload_gpu_memory,
            model_load.load_seconds,
            exc,
        )
        failed_attempt.update(_loaded_model_settings(model_load))
        load_attempts.append(failed_attempt)
        raise GemmaRecoveryError(
            "Gemma load runtime provenance collection failed",
            {
                "gemma_oom_recovery": _oom_recovery_record(
                    load_attempts,
                    attempted_offload_gpu_memory,
                    triggered=triggered,
                    tp_fallback_used=False,
                ),
                "failed_operation": "collect_load_runtime_provenance",
                "underlying_error_type": type(exc).__name__,
                "underlying_error": str(exc),
            },
        ) from exc
    load_attempts.append(attempt)


def _failed_load_attempt(
    offload_used: bool,
    offload_gpu_memory: str | None,
    load_seconds: float,
    exc: Exception,
) -> dict[str, object]:
    return {
        **_requested_load_settings(offload_used, offload_gpu_memory),
        "model_load_state": "load_failed",
        "outcome": "error",
        "load_seconds": load_seconds,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _requested_load_settings(
    offload_used: bool,
    offload_gpu_memory: str | None,
) -> dict[str, object]:
    return {
        "offload_used": offload_used,
        "offload_gpu_memory": offload_gpu_memory if offload_used else None,
        "offload_cpu_memory": _offload_cpu_memory if offload_used else None,
        "offload_folder": str(_offload_folder) if offload_used else None,
        "attn_implementation_requested": _attn_implementation or None,
        "dtype_requested": MODEL_DTYPE_REQUESTED,
        "device_map_requested": MODEL_DEVICE_MAP_REQUESTED,
    }


def _loaded_model_settings(model_load: GemmaModelLoad) -> dict[str, object]:
    return {
        "model_load_state": model_load.model_load_state,
        "offload_used": model_load.offload_used,
        "offload_gpu_memory": model_load.offload_gpu_memory,
        "offload_cpu_memory": model_load.offload_cpu_memory,
        "offload_folder": model_load.offload_folder,
        "attn_implementation_requested": model_load.attn_implementation_requested,
        "dtype_requested": MODEL_DTYPE_REQUESTED,
        "device_map_requested": MODEL_DEVICE_MAP_REQUESTED,
    }


def _oom_recovery_record(
    load_attempts: list[dict[str, object]],
    attempted_offload_gpu_memory: list[str],
    *,
    triggered: bool,
    tp_fallback_used: bool,
) -> dict[str, object]:
    return {
        "trigger": "cuda_oom" if triggered else None,
        "auto_offload_retry_enabled": _auto_offload_retry,
        "offload_candidates": offload_gpu_memory_candidates(),
        "offload_attempted_gpu_memory": list(attempted_offload_gpu_memory),
        "load_attempts": list(load_attempts),
        "tp_fallback_enabled": _tp_oom_fallback,
        "tp_nproc_requested": _tp_nproc,
        "tp_fallback_used": tp_fallback_used,
    }


def _resolved_attention_implementation(model: object) -> str:
    config = getattr(model, "config", None)
    resolved = getattr(config, "_attn_implementation", None)
    if not isinstance(resolved, str) or not resolved:
        raise RuntimeError(
            "loaded Gemma model does not expose config._attn_implementation"
        )
    return resolved


RUNNER = InferenceRunner(
    model_name=MODEL_NAME,
    model_path=MODEL_PATH,
    model_dir=MODEL_DIR,
    log_dir=LOG_DIR,
    infer=infer,
    print_status=print_status,
    description="Run gemma4 inference.",
)


def infer_from_payload(payload: dict) -> InferenceResult:
    return RUNNER.infer_from_payload(payload)


def add_cli_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--offload",
        action="store_true",
        default=DEFAULT_ALWAYS_OFFLOAD,
        help="Load with CPU/disk offload from the start. Slower, but can avoid OOM.",
    )
    parser.add_argument(
        "--disable-oom-offload-retry",
        action="store_true",
        help="Disable the default retry with CPU/disk offload after CUDA OOM.",
    )
    parser.add_argument(
        "--offload-folder",
        type=Path,
        default=DEFAULT_OFFLOAD_FOLDER,
        help="Folder used by Transformers for disk offload. Default: %(default)s.",
    )
    parser.add_argument(
        "--offload-gpu-memory",
        default=DEFAULT_OFFLOAD_GPU_MEMORY,
        help="GPU memory budget used when offload mode loads the model. Default: %(default)s.",
    )
    parser.add_argument(
        "--offload-retry-gpu-memory",
        default=",".join(DEFAULT_OFFLOAD_RETRY_GPU_MEMORY),
        help=(
            "Comma-separated lower GPU memory budgets to try if generation still OOMs "
            "after loading with offload. Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--offload-cpu-memory",
        default=DEFAULT_OFFLOAD_CPU_MEMORY,
        help="CPU memory budget used when offload mode loads the model. Default: %(default)s.",
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        help=(
            "Optional Transformers attention implementation, for example 'sdpa'. "
            "Default: GEMMA4_ATTN_IMPLEMENTATION or empty."
        ),
    )
    parser.add_argument(
        "--cuda-cleanup-interval",
        type=int,
        default=DEFAULT_CUDA_CLEANUP_INTERVAL,
        help=(
            "Run Python GC and clear unused CUDA cache every N JSONL records. "
            "Use 0 to disable. Default: 50."
        ),
    )
    parser.add_argument(
        "--disable-tp-oom-fallback",
        action="store_true",
        default=not DEFAULT_TP_OOM_FALLBACK,
        help="Disable tensor-parallel fallback after CUDA OOM retries are exhausted.",
    )
    parser.add_argument(
        "--tp-nproc",
        default=DEFAULT_TP_NPROC,
        help="Number of tensor-parallel processes for OOM fallback. Default: %(default)s.",
    )


def validate_cli_args(parser: ArgumentParser, args) -> None:
    global _auto_offload_retry, _always_offload, _offload_folder, _offload_gpu_memory
    global _offload_retry_gpu_memory, _offload_cpu_memory, _attn_implementation
    global _tp_oom_fallback, _tp_nproc
    if args.cuda_cleanup_interval < 0:
        parser.error("--cuda-cleanup-interval must be 0 or greater")
    _auto_offload_retry = not args.disable_oom_offload_retry
    _always_offload = args.offload
    _offload_folder = args.offload_folder
    _offload_gpu_memory = args.offload_gpu_memory
    _offload_retry_gpu_memory = [
        value.strip()
        for value in args.offload_retry_gpu_memory.split(",")
        if value.strip()
    ]
    _offload_cpu_memory = args.offload_cpu_memory
    _attn_implementation = args.attn_implementation.strip()
    _tp_oom_fallback = not args.disable_tp_oom_fallback
    _tp_nproc = args.tp_nproc.strip()


def cleanup_after_single(args) -> None:
    if args.cuda_cleanup_interval <= 0:
        return
    print_status("cleaning CUDA memory after request")
    cleanup_cuda_memory()


def cleanup_after_record(record_index: int, args) -> None:
    maybe_cleanup_cuda_memory(record_index, args.cuda_cleanup_interval)


def main() -> int:
    return RUNNER.main(
        add_arguments=add_cli_arguments,
        validate_args=validate_cli_args,
        after_single=cleanup_after_single,
        after_record=cleanup_after_record,
    )


if __name__ == "__main__":
    raise SystemExit(main())
