from __future__ import annotations

import hashlib
from typing import Any, Mapping

from lib.artifacts import sha256_json
from lib.code.languages import prompt_fence_label
from lib.data import PromptRecord


SYSTEM_PROMPT = (
    "You are evaluating whether two source-code fragments are Type-4 code clones.\n"
    "Answer with exactly one word: Yes or No. Do not output anything else."
)

TYPE4_DEFINITION = "A Type-4 code clone pair consists of two code fragments that implement the same functionality but use different syntax or structure."

PROMPT_TEMPLATES = {
    "type4_clone_definition_prompt": """You are given two source-code fragments.

""" + TYPE4_DEFINITION + """

Determine whether the following two fragments are Type-4 code clones.

[Code fragment 1]
```{language}
{method_1}
```

[Code fragment 2]
```{language}
{method_2}
```""",
}


def build_clone_detection_records(
    record: Mapping[str, Any],
    upstream_manifest_hash: str,
    *,
    variants: tuple[str, ...] = ("type4_clone_definition_prompt",),
) -> list[PromptRecord]:
    pair_id = _required_string(record, "pair_id")
    language = _required_string(record, "language")
    methods = record.get("methods")
    if not isinstance(methods, list) or len(methods) != 2:
        raise ValueError("clone prompt record must contain exactly two methods")
    left, right = methods
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        raise ValueError("clone prompt methods must be objects")
    left_code = _required_string(left, "code")
    right_code = _required_string(right, "code")
    prompt_metadata = {
        "id": pair_id,
        "pair_id": pair_id,
        "dataset": _required_string(record, "dataset"),
        "language": language,
        "condition": _required_string(record, "condition"),
        "expected_label": _required_string(record, "expected_label"),
    }
    code_language = prompt_fence_label(language)
    records: list[PromptRecord] = []
    for variant in variants:
        try:
            template = PROMPT_TEMPLATES[variant]
        except KeyError as exc:
            raise ValueError(f"unsupported prompt variant: {variant}") from exc
        stable = hashlib.sha256(f"{pair_id}\0{variant}".encode("utf-8")).hexdigest()[:20]
        prompt_input = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": template.format(
                    language=code_language,
                    method_1=left_code,
                    method_2=right_code,
                ),
            },
        ]
        records.append(
            PromptRecord(
                id=f"clone-detection-{stable}",
                task="clone_detection",
                prompt_variant=variant,
                input=prompt_input,
                metadata=prompt_metadata,
                provenance={
                    "left_method_hash": _required_string(left, "code_hash"),
                    "right_method_hash": _required_string(right, "code_hash"),
                    "input_hash": sha256_json(prompt_input),
                    "upstream_manifest_hash": upstream_manifest_hash,
                },
            )
        )
    return records


def _required_string(value: Mapping[str, Any], name: str) -> str:
    item = value.get(name)
    if not isinstance(item, str) or not item:
        raise ValueError(f"clone prompt {name} must be a non-empty string")
    return item
