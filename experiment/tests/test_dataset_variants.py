from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset_variants.mask import build_mask_variant
from dataset_variants.original import (
    ParseContext,
    SourceMetadataPolicy,
    SourceSet,
    build_original_variant,
)
from dataset_variants.run import default_source_sets
from lib.data import read_jsonl


VALID_0 = """class Pair {
    // removed from canonical code
    int first(int value) { return value + 1; }
    int second(int value) { return value + 1; }
}
"""

VALID_1 = """class Pair {
    int third(int value) { return value - 1; }
    int fourth(int value) { return value - 1; }
}
"""

CONSTRUCTORS = """class Pair {
    Pair(int value) { }
    Pair(String value) { }
}
"""


class DatasetVariantTest(unittest.TestCase):
    def test_default_source_sets_declare_raw_parse_contexts(self) -> None:
        configured = default_source_sets(Path("/repo"))

        self.assertEqual(
            [
                (
                    item.dataset,
                    item.language,
                    item.parse_context.value,
                    item.metadata_policy.value,
                )
                for item in configured
            ],
            [
                ("femp", "java", "compilation_unit", "none"),
                ("scb", "c", "compilation_unit", "scb_stackoverflow_header"),
                ("scb", "cs", "class_member_fragment", "scb_stackoverflow_header"),
                ("scb", "java", "compilation_unit", "scb_stackoverflow_header"),
                ("scb", "py", "compilation_unit", "none"),
            ],
        )

    def test_original_requires_declared_stackoverflow_question_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            header_10 = VALID_0.replace(
                "class Pair {",
                "class Pair {\n/* Stack overflow Question #: 10 */",
            )
            header_20 = VALID_1.replace(
                "class Pair {",
                "class Pair {\n/* Stack overflow Question #: 20 */",
            )
            (sources / "Clone0.java").write_text(header_10, encoding="utf-8")
            (sources / "Clone1.java").write_text(header_20, encoding="utf-8")
            (sources / "Clone2.java").write_text(VALID_1, encoding="utf-8")
            duplicate_header = VALID_1.replace(
                "class Pair {",
                "class Pair {\n/* Stack overflow Question #: 30 */"
                "\n/* Stack overflow Question #: 31 */",
            )
            (sources / "Clone3.java").write_text(
                duplicate_header,
                encoding="utf-8",
            )
            output = root / "original"

            result = build_original_variant(
                (
                    SourceSet(
                        "fixture",
                        "java",
                        sources,
                        ParseContext.COMPILATION_UNIT,
                        metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
                    ),
                ),
                output,
                seed=7,
            )

            records = list(read_jsonl(output / "records.jsonl"))
            clone_records = [
                record for record in records
                if record["expected_label"] == "Clone"
            ]
            self.assertEqual(result.clone_count, 2)
            self.assertEqual(
                [record["provenance"]["stackoverflow_question_id"] for record in clone_records],
                ["10", "20"],
            )
            metadata_error = next(
                error for error in read_jsonl(output / "errors.jsonl")
                if error["source_id"] == "fixture/java/Clone2"
            )
            self.assertEqual(metadata_error["operation"], "extract_source_metadata")
            self.assertEqual(metadata_error["error_category"], "source_metadata_error")
            self.assertEqual(
                metadata_error["metadata_policy"],
                "scb_stackoverflow_header",
            )
            duplicate_error = next(
                error for error in read_jsonl(output / "errors.jsonl")
                if error["source_id"] == "fixture/java/Clone3"
            )
            self.assertIn("found 2", duplicate_error["error"])

    def test_original_records_source_read_failure_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            first = sources / "Clone0.java"
            second = sources / "Clone1.java"
            first.write_text(VALID_0, encoding="utf-8")
            second.write_text(VALID_1, encoding="utf-8")

            from dataset_variants import original

            real_hash = original.sha256_file

            def hash_source(path: Path) -> str:
                if path == second.resolve():
                    raise OSError("hash read failed")
                return real_hash(path)

            with patch.object(original, "sha256_file", side_effect=hash_source):
                result = build_original_variant(
                    (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),), root / "original", seed=7
                )

            errors = list(read_jsonl(root / "original/errors.jsonl"))
            source_error = next(
                error for error in errors if error["source_id"] == "fixture/java/Clone1"
            )
            self.assertEqual(result.clone_count, 1)
            self.assertEqual(source_error["operation"], "read_original_source")
            self.assertEqual(source_error["error_category"], "source_read_error")
            self.assertEqual(source_error["error"], "hash read failed")
            self.assertEqual(
                source_error["parse_context"], "compilation_unit"
            )

    def test_original_records_decode_failure_and_accepts_later_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone1.java").write_bytes(b"class Pair {\xff}")
            (sources / "Clone2.java").write_text(VALID_1, encoding="utf-8")

            result = build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),), root / "original", seed=7
            )

            errors = list(read_jsonl(root / "original/errors.jsonl"))
            self.assertEqual(result.clone_count, 2)
            self.assertEqual(result.nonclone_count, 2)
            self.assertEqual(result.error_count, 1)
            self.assertEqual(errors[0]["source_id"], "fixture/java/Clone1")
            self.assertEqual(errors[0]["operation"], "read_original_source")
            self.assertEqual(errors[0]["error_category"], "source_read_error")
            manifest = json.loads(
                (root / "original/manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(
                manifest["counts"], {"success": 4, "skip": 0, "error": 1}
            )
            records = list(read_jsonl(root / "original/records.jsonl"))
            self.assertTrue(
                any(record["pair_id"] == "fixture/java/Clone2" for record in records)
            )

    def test_original_persists_source_and_group_errors_when_too_few_clones_remain(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone1.java").write_text(CONSTRUCTORS, encoding="utf-8")
            output = root / "original"

            result = build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),), output, seed=7
            )

            errors = list(read_jsonl(output / "errors.jsonl"))
            self.assertEqual(result.clone_count, 1)
            self.assertEqual(result.nonclone_count, 0)
            self.assertEqual(result.error_count, 2)
            self.assertEqual(
                {error["error_category"] for error in errors},
                {"method_cardinality_error", "group_cardinality_error"},
            )
            group_error = next(
                error for error in errors
                if error["error_category"] == "group_cardinality_error"
            )
            self.assertEqual(group_error["parse_contexts"], ["compilation_unit"])
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"], {"success": 1, "skip": 0, "error": 2})

    def test_original_rejects_same_source_id_across_source_set_roots(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            (first / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (first / "Clone1.java").write_text(VALID_0, encoding="utf-8")
            (second / "Clone0.java").write_text(VALID_1, encoding="utf-8")
            (second / "Clone2.java").write_text(VALID_1, encoding="utf-8")
            output = root / "original"

            result = build_original_variant(
                (
                    SourceSet("fixture", "java", first, ParseContext.COMPILATION_UNIT),
                    SourceSet("fixture", "java", second, ParseContext.COMPILATION_UNIT),
                ),
                output,
                seed=7,
            )

            self.assertEqual(result.clone_count, 2)
            self.assertEqual(result.error_count, 1)
            errors = list(read_jsonl(output / "errors.jsonl"))
            self.assertEqual(errors[0]["source_id"], "fixture/java/Clone0")
            self.assertEqual(errors[0]["error_category"], "source_cardinality_error")
            self.assertEqual(
                errors[0]["input_paths"],
                [
                    str((first / "Clone0.java").resolve()),
                    str((second / "Clone0.java").resolve()),
                ],
            )
            self.assertEqual(
                errors[0]["parse_contexts"],
                ["compilation_unit", "compilation_unit"],
            )

    def test_original_rejects_extensionless_and_extension_source_id_collision(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone1.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone2.java").write_text(VALID_1, encoding="utf-8")
            output = root / "original"

            result = build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT, include_extensionless=True),),
                output,
                seed=7,
            )

            self.assertEqual(result.error_count, 1)
            errors = list(read_jsonl(output / "errors.jsonl"))
            self.assertEqual(errors[0]["source_id"], "fixture/java/Clone0")
            self.assertEqual(errors[0]["error_category"], "source_cardinality_error")
            self.assertEqual(len(errors[0]["input_paths"]), 2)

    def test_nonclone_uses_every_source_method_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            for index in range(4):
                source = VALID_0 if index % 2 == 0 else VALID_1
                (sources / f"Clone{index}.java").write_text(source, encoding="utf-8")

            build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),),
                root / "original",
                seed=1,
            )

            records = list(read_jsonl(root / "original/records.jsonl"))
            actual = Counter(
                (method["source_pair_id"], method["source_method_index"])
                for record in records
                if record["expected_label"] == "NonClone"
                for method in record["methods"]
            )
            expected = Counter(
                {
                    (f"fixture/java/Clone{source_index}", method_index): 1
                    for source_index in range(4)
                    for method_index in range(2)
                }
            )
            self.assertEqual(actual, expected)
            second_output = root / "original-second"
            build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),),
                second_output,
                seed=1,
            )
            self.assertEqual(
                (root / "original/records.jsonl").read_text(encoding="utf-8"),
                (second_output / "records.jsonl").read_text(encoding="utf-8"),
            )
            manifest = json.loads(
                (root / "original/manifest.json").read_text(encoding="utf-8")
            )
            generation = manifest["configuration"]["nonclone_generation"]
            self.assertEqual(
                generation["policy"],
                "seeded_conflict_bucket_matching",
            )
            self.assertGreaterEqual(
                generation["groups"]["fixture/java"]["matching_steps"],
                1,
            )

    def test_nonclone_matching_forbids_same_question(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            question_by_source = {
                "fixture/java/Clone0": "10",
                "fixture/java/Clone1": "10",
                "fixture/java/Clone2": "20",
                "fixture/java/Clone3": "30",
            }
            for index in range(4):
                source_id = f"fixture/java/Clone{index}"
                source = (VALID_0 if index % 2 == 0 else VALID_1).replace(
                    "class Pair {",
                    "class Pair {\n/* Stack overflow Question #: "
                    f"{question_by_source[source_id]} */",
                )
                (sources / f"Clone{index}.java").write_text(source, encoding="utf-8")

            build_original_variant(
                (
                    SourceSet(
                        "fixture",
                        "java",
                        sources,
                        ParseContext.COMPILATION_UNIT,
                        metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
                    ),
                ),
                root / "original",
                seed=4,
            )

            records = [
                record for record in read_jsonl(root / "original/records.jsonl")
                if record["expected_label"] == "NonClone"
            ]
            for record in records:
                left = record["methods"][0]["source_pair_id"]
                right = record["methods"][1]["source_pair_id"]
                self.assertNotEqual(
                    question_by_source[left],
                    question_by_source[right],
                )
                self.assertEqual(
                    record["provenance"]["left_source_question_id"],
                    question_by_source[left],
                )
                self.assertEqual(
                    record["provenance"]["right_source_question_id"],
                    question_by_source[right],
                )

    def test_nonclone_matching_handles_feasible_half_population_question_group(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            for index in range(20):
                question_id = "10" if index < 10 else str(100 + index)
                source = (VALID_0 if index % 2 == 0 else VALID_1).replace(
                    "class Pair {",
                    "class Pair {\n/* Stack overflow Question #: "
                    f"{question_id} */",
                )
                (sources / f"Clone{index}.java").write_text(source, encoding="utf-8")

            result = build_original_variant(
                (
                    SourceSet(
                        "fixture",
                        "java",
                        sources,
                        ParseContext.COMPILATION_UNIT,
                        metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
                    ),
                ),
                root / "original",
                seed=20260812,
            )

            self.assertEqual(result.clone_count, 20)
            self.assertEqual(result.nonclone_count, 20)
            self.assertFalse(
                any(
                    error["error_category"] == "nonclone_matching_error"
                    for error in read_jsonl(root / "original/errors.jsonl")
                )
            )

    def test_nonclone_matching_exhaustion_is_recorded_without_partial_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            for index, base in enumerate((VALID_0, VALID_1)):
                source = base.replace(
                    "class Pair {",
                    "class Pair {\n/* Stack overflow Question #: 10 */",
                )
                (sources / f"Clone{index}.java").write_text(source, encoding="utf-8")

            result = build_original_variant(
                (
                    SourceSet(
                        "fixture",
                        "java",
                        sources,
                        ParseContext.COMPILATION_UNIT,
                        metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
                    ),
                ),
                root / "original",
                seed=7,
            )

            self.assertEqual(result.clone_count, 2)
            self.assertEqual(result.nonclone_count, 0)
            records = list(read_jsonl(root / "original/records.jsonl"))
            self.assertEqual(
                [record["expected_label"] for record in records],
                ["Clone", "Clone"],
            )
            matching_error = next(
                error for error in read_jsonl(root / "original/errors.jsonl")
                if error["error_category"] == "nonclone_matching_error"
            )
            self.assertEqual(
                matching_error["operation"],
                "build_constrained_nonclone_pairs",
            )
            self.assertIn("could not generate", matching_error["error"])

    def test_original_stores_only_validated_method_pairs_and_generated_nonclones(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone1.java").write_text(VALID_1, encoding="utf-8")
            (sources / "Clone2.java").write_text(CONSTRUCTORS, encoding="utf-8")
            output = root / "original"

            result = build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),),
                output,
                seed=7,
            )

            records = list(read_jsonl(output / "records.jsonl"))
            errors = list(read_jsonl(output / "errors.jsonl"))
            self.assertEqual(result.clone_count, 2)
            self.assertEqual(result.nonclone_count, 2)
            self.assertEqual(len(records), 4)
            self.assertEqual(
                [record["record_id"] for record in records],
                [
                    "fixture/java/original/Clone0",
                    "fixture/java/original/Clone1",
                    "fixture/java/original/NonClone0",
                    "fixture/java/original/NonClone1",
                ],
            )
            self.assertTrue(all(record["condition"] == "original" for record in records))
            self.assertTrue(all(len(record["methods"]) == 2 for record in records))
            self.assertNotIn("removed from canonical code", records[0]["methods"][0]["code"])
            nonclone_methods = [
                method
                for record in records
                if record["expected_label"] == "NonClone"
                for method in record["methods"]
            ]
            self.assertEqual(
                Counter(method["source_pair_id"] for method in nonclone_methods),
                {
                    "fixture/java/Clone0": 2,
                    "fixture/java/Clone1": 2,
                },
            )
            self.assertEqual(
                Counter(method["source_method_index"] for method in nonclone_methods),
                {0: 2, 1: 2},
            )
            self.assertTrue(
                all(
                    record["methods"][0]["source_pair_id"]
                    != record["methods"][1]["source_pair_id"]
                    for record in records
                    if record["expected_label"] == "NonClone"
                )
            )
            self.assertIn("mask_preflight_hash", records[0]["provenance"])
            self.assertEqual(records[0]["transformation"]["mask_preflight"], "mask")
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["source_id"], "fixture/java/Clone2")
            self.assertIn("exactly 2 methods; found 0", errors[0]["error"])
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                errors[0]["parse_context"], "compilation_unit"
            )
            self.assertEqual(manifest["counts"], {"success": 4, "skip": 0, "error": 1})
            self.assertEqual(manifest["configuration"]["mask_preflight"], "mask")

    def test_original_parses_declared_class_member_fragments(self) -> None:
        source = """public int first(int value) { return value + 1; }
public int second(int value) { return value - 1; }
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0.cs").write_text(source, encoding="utf-8")
            (sources / "Clone1.cs").write_text(source, encoding="utf-8")
            output = root / "original"

            result = build_original_variant(
                (
                    SourceSet(
                        "fixture",
                        "cs",
                        sources,
                        parse_context=ParseContext.CLASS_MEMBER_FRAGMENT,
                    ),
                ),
                output,
                seed=7,
            )

            self.assertEqual(result.clone_count, 2)
            self.assertEqual(result.nonclone_count, 2)
            self.assertEqual(result.error_count, 0)
            records = list(read_jsonl(output / "records.jsonl"))
            self.assertEqual(len(records), 4)
            self.assertTrue(
                all(
                    record["provenance"]["parse_context"]
                    == "class_member_fragment"
                    for record in records
                    if record["expected_label"] == "Clone"
                )
            )
            self.assertTrue(
                all(
                    record["provenance"]["left_parse_context"]
                    == "class_member_fragment"
                    and record["provenance"]["right_parse_context"]
                    == "class_member_fragment"
                    for record in records
                    if record["expected_label"] == "NonClone"
                )
            )
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["configuration"]["source_sets"][0]["parse_context"],
                "class_member_fragment",
            )


    def test_mask_is_derived_from_original_without_record_skips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone1.java").write_text(VALID_1, encoding="utf-8")
            original = root / "original"
            masked = root / "mask"
            build_original_variant(
                (SourceSet("fixture", "java", sources, ParseContext.COMPILATION_UNIT),),
                original,
                seed=7,
            )

            result = build_mask_variant(original, masked)

            original_records = list(read_jsonl(original / "records.jsonl"))
            mask_records = list(read_jsonl(masked / "records.jsonl"))
            self.assertEqual(result.record_count, 4)
            self.assertEqual(result.error_count, 0)
            self.assertEqual(
                [record["pair_id"] for record in mask_records],
                [record["pair_id"] for record in original_records],
            )
            self.assertEqual(
                [record["record_id"] for record in mask_records],
                [
                    value["record_id"].replace("/original/", "/mask/")
                    for value in original_records
                ],
            )
            self.assertTrue(all(record["condition"] == "mask" for record in mask_records))
            self.assertTrue(
                all(record["transformation"]["kind"] == "mask" for record in mask_records)
            )
            for record in mask_records:
                self.assertEqual(
                    [item["name"] for item in record["methods"]],
                    ["method_0", "method_1"],
                )
                self.assertIn("method_0", record["methods"][0]["code"])
                self.assertIn("method_1", record["methods"][1]["code"])
            self.assertEqual(
                mask_records[2]["methods"][0]["source_pair_id"],
                original_records[2]["methods"][0]["source_pair_id"],
            )
            self.assertTrue(
                all(
                    record["provenance"]["parse_context"] == "compilation_unit"
                    for record in mask_records
                    if record["expected_label"] == "Clone"
                )
            )
            self.assertTrue(
                all(
                    record["provenance"]["left_parse_context"]
                    == "compilation_unit"
                    and record["provenance"]["right_parse_context"]
                    == "compilation_unit"
                    for record in mask_records
                    if record["expected_label"] == "NonClone"
                )
            )
            self.assertEqual(list(read_jsonl(masked / "errors.jsonl")), [])

    def test_mask_records_each_failed_pair_and_continues_with_other_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "Clone0.java").write_text(VALID_0, encoding="utf-8")
            (sources / "Clone1.java").write_text(VALID_1, encoding="utf-8")
            original = root / "original"
            masked = root / "mask"
            build_original_variant(
                (
                    SourceSet(
                        "fixture", "java", sources, ParseContext.COMPILATION_UNIT
                    ),
                ),
                original,
                seed=7,
            )
            values = list(read_jsonl(original / "records.jsonl"))
            failed_clone = next(
                value for value in values if value["expected_label"] == "Clone"
            )
            failed_nonclone = next(
                value for value in values if value["expected_label"] == "NonClone"
            )
            failed_clone["methods"][0]["code"] = "int broken( {"
            failed_nonclone["methods"][0]["code"] = "int broken( {"
            (original / "records.jsonl").write_text(
                "".join(json.dumps(value, sort_keys=True) + "\n" for value in values),
                encoding="utf-8",
            )

            result = build_mask_variant(original, masked)

            self.assertEqual(result.record_count, 2)
            self.assertEqual(result.error_count, 2)
            errors = {
                error["record_id"]: error
                for error in read_jsonl(masked / "errors.jsonl")
            }
            clone_error = errors[failed_clone["record_id"]]
            self.assertEqual(clone_error["operation"], "mask_method_pair")
            self.assertEqual(clone_error["error_category"], "parse_error")
            self.assertEqual(clone_error["parse_context"], "compilation_unit")
            nonclone_error = errors[failed_nonclone["record_id"]]
            self.assertEqual(nonclone_error["operation"], "mask_method_pair")
            self.assertEqual(nonclone_error["error_category"], "parse_error")
            self.assertEqual(
                nonclone_error["left_parse_context"], "compilation_unit"
            )
            self.assertEqual(
                nonclone_error["right_parse_context"], "compilation_unit"
            )
            manifest = json.loads((masked / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"], {"success": 2, "skip": 0, "error": 2})


if __name__ == "__main__":
    unittest.main()
