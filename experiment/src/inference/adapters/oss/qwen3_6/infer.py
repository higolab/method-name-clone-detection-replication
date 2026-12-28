from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inference.adapters.oss.qwen3_6.cuda_transfer import (
    install_cpu_staged_cuda_transfer,
)

from inference.adapters.runtime.schema import GenerationConfig, InferenceResult, Prompt
from inference.adapters.runtime.runner import InferenceRunner
from inference.adapters.runtime.model_runtime import (
    make_status_printer,
    resolved_model_runtime,
)


MODEL_NAME = "qwen3_6"
MODEL_PATH = str(Path(__file__).resolve().parents[6] / "models" / "Qwen3.6-27B")
MODEL_DIR = Path(__file__).resolve().parent
LOG_DIR = MODEL_DIR / "log"

_tokenizer = None
_model = None
_model_load_seconds: float | None = None


print_status = make_status_printer(MODEL_NAME)
install_cpu_staged_cuda_transfer()


def load_model():
    global _tokenizer, _model, _model_load_seconds
    if _tokenizer is None or _model is None:
        print_status(f"loading tokenizer from {MODEL_PATH}")
        start = perf_counter()
        _tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
        )
        print_status("loading model weights")
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
        _model.eval()
        _model_load_seconds = perf_counter() - start
        print_status(f"model loaded in {_model_load_seconds:.3f}s")
    else:
        print_status("using already loaded model")
    return _tokenizer, _model, _model_load_seconds or 0.0

def infer(
    prompt: Prompt,
    config: GenerationConfig,
) -> InferenceResult:
    tokenizer, model, load_seconds = load_model()
    messages = prompt.to_messages()
    print_status(f"formatting prompt with {len(messages)} messages")
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    generation_kwargs = {
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.temperature > 0.0,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if config.temperature > 0.0:
        generation_kwargs["temperature"] = config.temperature

    print_status(
        "generating "
        f"max_new_tokens={config.max_new_tokens} "
        f"temperature={config.temperature} top_p={config.top_p} top_k={config.top_k}"
    )
    generation_start = perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)
    generation_seconds = perf_counter() - generation_start
    print_status(f"generation finished in {generation_seconds:.3f}s")

    input_token_count = inputs["input_ids"].shape[-1]
    output_ids = generated_ids[0][input_token_count:]
    response = tokenizer.decode(output_ids, skip_special_tokens=True)

    return InferenceResult(
        text=response,
        model_name=MODEL_NAME,
        model_path=MODEL_PATH,
        prompt=prompt,
        generation_config=config,
        metadata={
            "input_tokens": input_token_count,
            "output_tokens": int(output_ids.shape[-1]),
            "total_tokens": int(generated_ids.shape[-1]),
            "load_seconds": load_seconds,
            "generation_seconds": generation_seconds,
            "dtype_policy": "model_config",
            "device_map_policy": "auto",
            "cuda_transfer_policy": "cpu_staged_between_cuda_devices",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            **resolved_model_runtime(model),
        },
    )


RUNNER = InferenceRunner(
    model_name=MODEL_NAME,
    model_path=MODEL_PATH,
    model_dir=MODEL_DIR,
    log_dir=LOG_DIR,
    infer=infer,
    print_status=print_status,
    description="Run qwen3_6 inference.",
)


def infer_from_payload(payload: dict) -> InferenceResult:
    return RUNNER.infer_from_payload(payload)


def main() -> int:
    return RUNNER.main()


if __name__ == "__main__":
    raise SystemExit(main())
