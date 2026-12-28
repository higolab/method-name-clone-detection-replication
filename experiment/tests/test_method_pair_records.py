from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from lib.data import (
    JsonlValidationError,
    MethodCodeRecord,
    MethodPairRecord,
    read_jsonl,
    write_jsonl,
)


class MethodPairRecordTest(unittest.TestCase):
    def test_record_requires_exactly_two_methods_and_serializes_public_fields(self) -> None:
        left = MethodCodeRecord(0, "left", "int left() { return 1; }", "a" * 64, "fixture/java/Clone0", 0)
        right = MethodCodeRecord(1, "right", "int right() { return 1; }", "b" * 64, "fixture/java/Clone0", 1)
        record = MethodPairRecord(
            record_id="fixture/java/original/Clone0",
            pair_id="fixture/java/Clone0",
            dataset="fixture",
            language="java",
            condition="original",
            expected_label="Clone",
            methods=(left, right),
            transformation={"kind": "canonical"},
            provenance={"parse_strategy": "tree_sitter:raw"},
        )

        value = record.to_dict()

        self.assertEqual(value["record_id"], "fixture/java/original/Clone0")
        self.assertEqual([item["name"] for item in value["methods"]], ["left", "right"])
        with self.assertRaisesRegex(ValueError, "exactly two methods"):
            MethodPairRecord(
                record_id="fixture/java/original/broken",
                pair_id="fixture/java/broken",
                dataset="fixture",
                language="java",
                condition="original",
                expected_label="Clone",
                methods=(left,),
                transformation={},
                provenance={},
            )

    def test_jsonl_reader_rejects_duplicate_record_id_with_second_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            path.write_text(
                '{"record_id":"duplicate"}\n{"record_id":"duplicate"}\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(JsonlValidationError, r":2: duplicate record_id 'duplicate'"):
                list(read_jsonl(path))

    def test_schema_validates_method_pair_record(self) -> None:
        schema = Path(__file__).resolve().parents[1] / "schemas" / "method-pair-record-v1.json"
        left = MethodCodeRecord(0, "left", "int left() {}", "a" * 64, "fixture/java/Clone0", 0)
        right = MethodCodeRecord(1, "right", "int right() {}", "b" * 64, "fixture/java/Clone0", 1)
        record = MethodPairRecord(
            "fixture/java/original/Clone0",
            "fixture/java/Clone0",
            "fixture",
            "java",
            "original",
            "Clone",
            (left, right),
            {},
            {},
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            write_jsonl(path, [record.to_dict()], schema)
            self.assertEqual(len(list(read_jsonl(path, schema))), 1)


    def test_schema_reader_rejects_more_than_two_methods(self) -> None:
        schema = Path(__file__).resolve().parents[1] / "schemas" / "method-pair-record-v1.json"
        method = {
            "index": 0,
            "name": "method",
            "code": "int method() {}",
            "code_hash": "a" * 64,
            "source_pair_id": "fixture/java/Clone0",
            "source_method_index": 0,
        }
        value = {
            "schema_version": "1.0",
            "record_id": "fixture/java/original/Clone0",
            "pair_id": "fixture/java/Clone0",
            "dataset": "fixture",
            "language": "java",
            "condition": "original",
            "expected_label": "Clone",
            "methods": [method, method, method],
            "transformation": {},
            "provenance": {},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            path.write_text(json.dumps(value) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(JsonlValidationError, "more than maxItems"):
                list(read_jsonl(path, schema))

    def test_schema_reader_rejects_non_sha256_code_hash(self) -> None:
        schema = Path(__file__).resolve().parents[1] / "schemas" / "method-pair-record-v1.json"
        methods = [
            {
                "index": index,
                "name": f"method_{index}",
                "code": f"int method_{index}() {{}}",
                "code_hash": "not-a-sha256",
                "source_pair_id": "fixture/java/Clone0",
                "source_method_index": index,
            }
            for index in (0, 1)
        ]
        value = {
            "schema_version": "1.0",
            "record_id": "fixture/java/original/Clone0",
            "pair_id": "fixture/java/Clone0",
            "dataset": "fixture",
            "language": "java",
            "condition": "original",
            "expected_label": "Clone",
            "methods": methods,
            "transformation": {},
            "provenance": {},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            path.write_text(json.dumps(value) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(JsonlValidationError, "does not match pattern"):
                list(read_jsonl(path, schema))


if __name__ == "__main__":
    unittest.main()
