from __future__ import annotations

from .schema import GenerationConfig


LLM_GENERATION_CONFIG = GenerationConfig(
    max_new_tokens=16,
    temperature=0.0,
    top_p=1.0,
    top_k=1,
)
