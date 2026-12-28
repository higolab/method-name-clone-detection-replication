from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from lib.data import JsonlValidationError, read_jsonl


class JsonlIdentityTest(unittest.TestCase):
    def test_duplicate_id_reports_second_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text('{"id":"same"}\n{"id":"same"}\n', encoding="utf-8")
            with self.assertRaisesRegex(JsonlValidationError, r":2: duplicate id"):
                list(read_jsonl(path))

    def test_nested_condition_const_reports_line(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "metadata": {
                    "type": "object",
                    "required": ["condition"],
                    "properties": {"condition": {"const": "original"}},
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps({"metadata": {"condition": "mask"}}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(JsonlValidationError, r":1: .*must equal 'original'"):
                list(read_jsonl(path, schema))


if __name__ == "__main__":
    unittest.main()
