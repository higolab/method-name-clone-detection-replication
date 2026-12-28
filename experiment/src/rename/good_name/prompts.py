from __future__ import annotations

import hashlib
from typing import Any, Mapping

from lib.artifacts import sha256_json
from lib.code.languages import prompt_fence_label
from lib.data import PromptRecord


LANGUAGE_PROMPT_DETAILS = {
    "c": ("C", "snake_case"),
    "cs": ("C#", "PascalCase"),
    "java": ("Java", "camelCase"),
    "py": ("Python", "snake_case"),
}

PROMPT_TEMPLATE = """You are an experienced software developer. I will provide you with a function code. Please generate a high-quality function name for the provided function code. Note that a high-quality function name should follow the following coding conventions:
(1) Clearly convey the primary purpose of the function and accurately reflect its core functionality;
(2) Follow the naming conventions of the programming language, using {convention} for {display_language};
(3) Be concise yet descriptive, avoiding unnecessary words or redundancy;
(4) Avoid using generic or ambiguous terms and ensure clarity and readability.
The following is a function code:
Code:
```{code_language}
{method_source}
```

Return only the generated function name.
Do not include explanations, JSON, quotes, or code fences.
"""


def build_method_naming_record(
    record: Mapping[str, Any],
    method: Mapping[str, Any],
    upstream_manifest_hash: str,
) -> PromptRecord:
    language = _required_string(record, "language")
    try:
        display_language, convention = LANGUAGE_PROMPT_DETAILS[language]
    except KeyError as exc:
        raise ValueError(f"unsupported method-naming prompt language: {language}") from exc
    source_pair_id = _required_string(method, "source_pair_id")
    source_method_index = method.get("source_method_index")
    if type(source_method_index) is not int:
        raise ValueError("method source_method_index must be an integer")
    method_id = f"{source_pair_id}::{source_method_index}"
    prompt_input = [
        {
            "role": "user",
            "content": PROMPT_TEMPLATE.format(
                display_language=display_language,
                convention=convention,
                code_language=prompt_fence_label(language),
                method_source=_required_string(method, "code"),
            ),
        }
    ]
    stable_id = hashlib.sha256(method_id.encode("utf-8")).hexdigest()[:20]
    return PromptRecord(
        id=f"method-naming-{stable_id}",
        task="method_naming",
        prompt_variant="good_name",
        input=prompt_input,
        metadata={
            "id": method_id,
            "dataset": _required_string(record, "dataset"),
            "language": language,
            "condition": _required_string(record, "condition"),
            "source_pair_id": source_pair_id,
            "source_method_index": source_method_index,
            "masked_name": _required_string(method, "name"),
        },
        provenance={
            "method_hash": _required_string(method, "code_hash"),
            "input_hash": sha256_json(prompt_input),
            "upstream_manifest_hash": upstream_manifest_hash,
        },
    )


def _required_string(value: Mapping[str, Any], name: str) -> str:
    item = value.get(name)
    if not isinstance(item, str) or not item:
        raise ValueError(f"method-naming prompt {name} must be a non-empty string")
    return item
