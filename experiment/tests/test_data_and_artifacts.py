from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from lib.artifacts import AtomicDirectory, StepManifest, sha256_text
from lib.data import (
    JsonlValidationError,
    SourceQuery,
    discover_source_files,
    read_jsonl,
    read_source,
    write_jsonl,
)


class DataAndArtifactsTest(unittest.TestCase):
    def test_discovery_is_sorted_and_does_not_read_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "b.java").write_text("b", encoding="utf-8")
            (root / "a.java").write_text("a", encoding="utf-8")
            (root / "errors").mkdir()
            (root / "errors/ignored.java").write_text("ignored", encoding="utf-8")

            refs = discover_source_files(SourceQuery(root, (".java",)))

            self.assertEqual([item.relative_path.as_posix() for item in refs], ["a.java", "b.java"])
            self.assertFalse(hasattr(refs[0], "text"))
            self.assertEqual(read_source(refs[0]).text, "a")

    def test_discovery_can_select_only_clone_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Clone0.java").write_text("clone", encoding="utf-8")
            (root / "NonClone0.java").write_text("nonclone", encoding="utf-8")

            refs = discover_source_files(SourceQuery(root, (".java",), stem_prefix="Clone"))

            self.assertEqual([item.relative_path.name for item in refs], ["Clone0.java"])

    def test_jsonl_error_contains_path_and_line_number(self) -> None:
        schema = {
            "type": "object",
            "required": ["id"],
            "properties": {"id": {"type": "string"}},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            path.write_text('{"id":"ok"}\n{"missing":true}\n', encoding="utf-8")

            with self.assertRaisesRegex(JsonlValidationError, r"records\.jsonl:2"):
                list(read_jsonl(path, schema))

    def test_jsonl_writer_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            write_jsonl(path, [{"b": 2, "a": 1}])
            self.assertEqual(path.read_text(encoding="utf-8"), '{"a":1,"b":2}\n')

    def test_manifest_records_content_hashes_and_counts(self) -> None:
        manifest = StepManifest.create(
            step="mask",
            configuration={"condition": "mask"},
            inputs={"raw.java": "class Pair {}"},
            outputs={"masked.java": "class Pair {}"},
            counts={"success": 1, "skip": 0, "error": 0},
            strategies={"tree_sitter:raw": 1},
        )

        self.assertEqual(manifest.inputs["raw.java"], sha256_text("class Pair {}"))
        self.assertEqual(manifest.counts["success"], 1)
        self.assertEqual(manifest.status, "complete")

    def test_atomic_directory_refuses_implicit_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "output"
            target.mkdir()
            (target / "old.txt").write_text("old", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                with AtomicDirectory(target):
                    pass

            self.assertEqual((target / "old.txt").read_text(encoding="utf-8"), "old")

    def test_atomic_directory_replaces_only_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "output"
            target.mkdir()
            (target / "old.txt").write_text("old", encoding="utf-8")

            with AtomicDirectory(target, replace=True) as staging:
                (staging / "new.txt").write_text("new", encoding="utf-8")

            self.assertFalse((target / "old.txt").exists())
            self.assertEqual((target / "new.txt").read_text(encoding="utf-8"), "new")


if __name__ == "__main__":
    unittest.main()
