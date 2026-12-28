from __future__ import annotations

import hashlib
import json
import unittest

from prompts.clone_detection.builder import build_clone_detection_records
from rename.good_name.prompts import build_method_naming_record


class PromptStepsTest(unittest.TestCase):
    def test_clone_prompt_uses_fixed_system_instruction(self) -> None:
        left = "int left() { return 1; }\n"
        right = "int right() { return 1; }\n"
        record = {
            "pair_id": "fixture/java/Clone0",
            "dataset": "fixture",
            "language": "java",
            "condition": "original",
            "expected_label": "Clone",
            "methods": [
                {
                    "index": 0,
                    "code": left,
                    "code_hash": hashlib.sha256(left.encode()).hexdigest(),
                },
                {
                    "index": 1,
                    "code": right,
                    "code_hash": hashlib.sha256(right.encode()).hexdigest(),
                },
            ],
        }

        prompt = build_clone_detection_records(record, "original-manifest")[0]

        self.assertEqual(
            prompt.input[0],
            {
                "role": "system",
                "content": (
                    "You are evaluating whether two source-code fragments are Type-4 "
                    "code clones.\nAnswer with exactly one word: Yes or No. Do not "
                    "output anything else."
                ),
            },
        )

    def test_method_naming_preserves_language_conventions_and_fence_labels(self) -> None:
        cases = {
            "c": ("C", "snake_case", "c", "int method_0(int value) { return value; }\n"),
            "cs": ("C#", "PascalCase", "csharp", "int method_0(int value) { return value; }\n"),
            "java": ("Java", "camelCase", "java", "int method_0(int value) { return value; }\n"),
            "py": ("Python", "snake_case", "python", "def method_0(value):\n    return value\n"),
        }
        for language, (display_language, convention, fence_label, code) in cases.items():
            with self.subTest(language=language):
                prompt = build_method_naming_record(
                    {"dataset": "fixture", "language": language, "condition": "mask"},
                    {
                        "name": "method_0",
                        "code": code,
                        "code_hash": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                        "source_pair_id": f"fixture/{language}/Clone0",
                        "source_method_index": 0,
                    },
                    "mask-manifest",
                )
                content = prompt.input[0]["content"]
                self.assertIn(f"using {convention} for {display_language}", content)
                self.assertIn(f"```{fence_label}", content)

    def test_method_naming_preserves_template_and_uses_source_method_identity(self) -> None:
        method = {
            "name": "method_1",
            "code": "int method_1(int value) { return value + 101; }\n",
            "code_hash": hashlib.sha256(
                b"int method_1(int value) { return value + 101; }\n"
            ).hexdigest(),
            "source_pair_id": "fixture/java/Clone0",
            "source_method_index": 1,
        }
        record = {
            "dataset": "fixture",
            "language": "java",
            "condition": "mask",
        }

        prompt = build_method_naming_record(record, method, "mask-manifest")

        self.assertEqual(
            prompt.id,
            "method-naming-"
            + hashlib.sha256(b"fixture/java/Clone0::1").hexdigest()[:20],
        )
        self.assertEqual(prompt.prompt_variant, "good_name")
        self.assertEqual(prompt.metadata["id"], "fixture/java/Clone0::1")
        content = prompt.input[0]["content"]
        self.assertIn("You are an experienced software developer.", content)
        self.assertIn("using camelCase for Java", content)
        self.assertIn(method["code"], content)
        self.assertIn("Return only the generated function name.", content)

    def test_clone_prompt_uses_stored_code_without_normalization_or_parsing(self) -> None:
        left = "int left() { /* canonical bytes */ return 1; }\n"
        right = "int right() { return 2; }\n"
        record = {
            "pair_id": "fixture/java/Clone0",
            "dataset": "fixture",
            "language": "java",
            "condition": "original",
            "expected_label": "Clone",
            "methods": [
                {"index": 0, "code": left, "code_hash": hashlib.sha256(left.encode()).hexdigest()},
                {"index": 1, "code": right, "code_hash": hashlib.sha256(right.encode()).hexdigest()},
            ],
        }

        prompt = build_clone_detection_records(record, "original-manifest")[0]

        self.assertEqual(prompt.prompt_variant, "type4_clone_definition_prompt")
        self.assertEqual(prompt.metadata["id"], "fixture/java/Clone0")
        self.assertIn(left, prompt.input[1]["content"])
        self.assertIn(right, prompt.input[1]["content"])
        self.assertEqual(
            prompt.provenance["input_hash"],
            hashlib.sha256(
                json.dumps(
                    prompt.input,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        )

    def test_clone_prompt_uses_minimal_type4_definition_without_name_priming(self) -> None:
        left = "int left() { return 1; }\n"
        right = "int right() { return 1; }\n"
        record = {
            "pair_id": "fixture/java/Clone0",
            "dataset": "fixture",
            "language": "java",
            "condition": "original",
            "expected_label": "Clone",
            "methods": [
                {
                    "index": 0,
                    "code": left,
                    "code_hash": hashlib.sha256(left.encode()).hexdigest(),
                },
                {
                    "index": 1,
                    "code": right,
                    "code_hash": hashlib.sha256(right.encode()).hexdigest(),
                },
            ],
        }

        prompt = build_clone_detection_records(record, "original-manifest")[0]

        self.assertEqual(
            prompt.input[1]["content"],
            """You are given two source-code fragments.

A Type-4 code clone pair consists of two code fragments that implement the same functionality but use different syntax or structure.

Determine whether the following two fragments are Type-4 code clones.

[Code fragment 1]
```java
int left() { return 1; }

```

[Code fragment 2]
```java
int right() { return 1; }

```""",
        )


if __name__ == "__main__":
    unittest.main()
