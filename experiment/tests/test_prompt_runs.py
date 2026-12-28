from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from lib.artifacts import StepManifest, sha256_json, sha256_text
from lib.data import CanonicalVariantError, write_jsonl
from prompts.run import (
    CloneDetectionBatchConfig,
    CloneDetectionRunConfig,
    MethodNamingRunConfig,
    run_clone_detection_prompt_batch,
    run_clone_detection_prompts,
    run_method_naming_prompts,
)


METHOD_PAIR_SCHEMA = (
    Path(__file__).resolve().parents[1] / "schemas" / "method-pair-record-v1.json"
)


def canonical_record(
    *,
    pair_id: str,
    condition: str,
    expected_label: str,
    left_code: str,
    right_code: str,
    left_source_pair_id: str | None = None,
    right_source_pair_id: str | None = None,
    left_source_method_index: int = 0,
    right_source_method_index: int = 1,
) -> dict[str, object]:
    dataset, language, _ = pair_id.split("/", 2)
    return {
        "schema_version": "1.0",
        "record_id": f"{dataset}/{language}/{condition}/{pair_id.rsplit('/', 1)[1]}",
        "pair_id": pair_id,
        "dataset": dataset,
        "language": language,
        "condition": condition,
        "expected_label": expected_label,
        "methods": [
            {
                "index": 0,
                "name": "method_0",
                "code": left_code,
                "code_hash": sha256_text(left_code),
                "source_pair_id": left_source_pair_id or pair_id,
                "source_method_index": left_source_method_index,
            },
            {
                "index": 1,
                "name": "method_1",
                "code": right_code,
                "code_hash": sha256_text(right_code),
                "source_pair_id": right_source_pair_id or pair_id,
                "source_method_index": right_source_method_index,
            },
        ],
        "transformation": {"kind": condition},
        "provenance": {"fixture": True},
    }


def write_variant(
    directory: Path,
    records: list[dict[str, object]],
    *,
    errors: list[dict[str, object]] | None = None,
    manifest_error_count: int = 0,
    status: str = "complete",
) -> None:
    directory.mkdir(parents=True)
    records_path = directory / "records.jsonl"
    write_jsonl(records_path, records, METHOD_PAIR_SCHEMA)
    records_text = records_path.read_text(encoding="utf-8")
    errors_path = directory / "errors.jsonl"
    write_jsonl(errors_path, errors or [])
    errors_text = errors_path.read_text(encoding="utf-8")
    StepManifest.create(
        step="dataset_variant_mask",
        configuration={"condition": records[0]["condition"]},
        inputs={},
        outputs={"records.jsonl": records_text, "errors.jsonl": errors_text},
        counts={"success": len(records), "skip": 0, "error": manifest_error_count},
        strategies={},
        status=status,
    ).write(directory / "manifest.json")


class PromptRunsTest(unittest.TestCase):
    def test_batch_generates_all_clone_detection_conditions_from_declared_variants(self) -> None:
        conditions = ("original", "mask", "good_name", "semantic_mismatch_name")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            variant_root = root / "dataset_variants"
            variants = []
            for condition in conditions:
                variant_dir = variant_root / condition
                write_variant(
                    variant_dir,
                    [canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition=condition,
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    )],
                )
                variants.append((condition, variant_dir))

            results = run_clone_detection_prompt_batch(CloneDetectionBatchConfig(
                dataset="fixture",
                language="java",
                variant_root=variant_root,
                variants=tuple(variants),
                output_root=root / "prompts/clone_detection",
            ))

            self.assertEqual([result.success_count for result in results], [1, 1, 1, 1])
            for condition in conditions:
                prompt_path = root / "prompts/clone_detection/fixture/java" / condition / "prompts.jsonl"
                self.assertTrue(prompt_path.is_file())
                prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
                self.assertEqual(prompt["metadata"]["condition"], condition)

    def test_batch_rejects_missing_condition_and_path_outside_variant_root_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            variant_root = root / "dataset_variants"
            output_root = root / "prompts"
            with self.assertRaisesRegex(ValueError, "exactly these conditions"):
                run_clone_detection_prompt_batch(CloneDetectionBatchConfig(
                    "fixture", "java", variant_root,
                    (("mask", variant_root / "mask"),), output_root,
                ))
            outside = root / "rename/good_name"
            conditions = ("original", "mask", "good_name", "semantic_mismatch_name")
            with self.assertRaisesRegex(ValueError, "must be under dataset variant root"):
                run_clone_detection_prompt_batch(CloneDetectionBatchConfig(
                    "fixture", "java", variant_root,
                    tuple((condition, outside if condition == "good_name" else variant_root / condition)
                          for condition in conditions),
                    output_root,
                ))
            self.assertFalse(output_root.exists())

    def test_batch_validates_every_variant_before_publishing_any_prompt(self) -> None:
        conditions = ("original", "mask", "good_name", "semantic_mismatch_name")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            variant_root = root / "dataset_variants"
            write_variant(
                variant_root / "original",
                [canonical_record(
                    pair_id="fixture/java/Clone0",
                    condition="original",
                    expected_label="Clone",
                    left_code="int method_0() { return 0; }\n",
                    right_code="int method_1() { return 1; }\n",
                )],
            )
            variants = tuple((condition, variant_root / condition) for condition in conditions)
            output_root = root / "prompts/clone_detection"

            with self.assertRaises(CanonicalVariantError):
                run_clone_detection_prompt_batch(CloneDetectionBatchConfig(
                    "fixture", "java", variant_root, variants, output_root,
                ))

            self.assertFalse(output_root.exists())

    def test_method_naming_selects_requested_group_from_complete_multi_group_variant(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="other/c/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0(void) { return 0; }\n",
                        right_code="int method_1(void) { return 1; }\n",
                    ),
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    ),
                ],
            )

            result = run_method_naming_prompts(
                MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
            )

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            prompts = [
                json.loads(line)
                for line in (root / "prompts/prompts.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [prompt["metadata"]["id"] for prompt in prompts],
                ["fixture/java/Clone0::0", "fixture/java/Clone0::1"],
            )

    def test_prompt_generation_rejects_empty_requested_group_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="other/c/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0(void) { return 0; }\n",
                        right_code="int method_1(void) { return 1; }\n",
                    )
                ],
            )

            with self.assertRaisesRegex(ValueError, "contains no records"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
                )

    def test_prompt_generation_rejects_record_with_wrong_manifest_condition(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    ),
                    canonical_record(
                        pair_id="other/c/Clone0",
                        condition="original",
                        expected_label="Clone",
                        left_code="int method_0(void) { return 0; }\n",
                        right_code="int method_1(void) { return 1; }\n",
                    ),
                ],
            )

            with self.assertRaisesRegex(ValueError, "record condition does not match requested condition"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
                )

    def test_method_naming_uses_only_clone_mask_methods_and_provenance_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            clone_left = "int method_0(int value) { return value + 1; }\n"
            clone_right = "int method_1(int value) { return value + 2; }\n"
            nonclone_left = "int method_0(int value) { return value - 1; }\n"
            nonclone_right = "int method_1(int value) { return value - 2; }\n"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code=clone_left,
                        right_code=clone_right,
                    ),
                    canonical_record(
                        pair_id="fixture/java/NonClone0",
                        condition="mask",
                        expected_label="NonClone",
                        left_code=nonclone_left,
                        right_code=nonclone_right,
                        left_source_pair_id="fixture/java/Clone1",
                        right_source_pair_id="fixture/java/Clone2",
                        left_source_method_index=1,
                        right_source_method_index=0,
                    ),
                ],
            )
            output = root / "prompts"

            result = run_method_naming_prompts(
                MethodNamingRunConfig("fixture", "java", "mask", mask, output)
            )

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            records = [
                json.loads(line)
                for line in (output / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [record["id"] for record in records],
                [
                    "method-naming-"
                    + hashlib.sha256(b"fixture/java/Clone0::0").hexdigest()[:20],
                    "method-naming-"
                    + hashlib.sha256(b"fixture/java/Clone0::1").hexdigest()[:20],
                ],
            )
            self.assertEqual(
                [record["metadata"] for record in records],
                [
                    {
                        "id": "fixture/java/Clone0::0",
                        "dataset": "fixture",
                        "language": "java",
                        "condition": "mask",
                        "source_pair_id": "fixture/java/Clone0",
                        "source_method_index": 0,
                        "masked_name": "method_0",
                    },
                    {
                        "id": "fixture/java/Clone0::1",
                        "dataset": "fixture",
                        "language": "java",
                        "condition": "mask",
                        "source_pair_id": "fixture/java/Clone0",
                        "source_method_index": 1,
                        "masked_name": "method_1",
                    },
                ],
            )
            prompt_contents = [record["input"][0]["content"] for record in records]
            self.assertEqual(
                [clone_left in content for content in prompt_contents], [True, False]
            )
            self.assertEqual(
                [clone_right in content for content in prompt_contents], [False, True]
            )
            self.assertTrue(all(nonclone_left not in content for content in prompt_contents))
            self.assertTrue(all(nonclone_right not in content for content in prompt_contents))
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertIn("variant/errors.jsonl", manifest["inputs"])

    def test_prompt_generation_rejects_unrecorded_variant_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    )
                ],
                errors=[{"record_id": "fixture/java/mask/Clone0", "error": "fixture"}],
            )

            with self.assertRaisesRegex(ValueError, "errors row count"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
                )

    def test_prompt_generation_rejects_modified_errors_jsonl_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    )
                ],
            )
            manifest_path = mask / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["outputs"]["errors.jsonl"] = "0" * 64
            stable_names = (
                "schema_version",
                "step",
                "status",
                "configuration",
                "inputs",
                "outputs",
                "counts",
                "strategies",
                "dependencies",
            )
            manifest["content_hash"] = sha256_json(
                {name: manifest[name] for name in stable_names}
            )
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "errors.jsonl hash"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
                )

    def test_prompt_generation_rejects_clone_with_mismatched_method_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                        left_source_pair_id="fixture/java/Clone1",
                    )
                ],
            )

            with self.assertRaisesRegex(ValueError, "Clone method provenance"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
                )

    def test_clone_detection_copies_canonical_method_code_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            left = "int left(int value) { // preserve this comment\n return value; }\n"
            right = "int right(int value) { return value + 1; }\n"
            write_variant(
                original,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="original",
                        expected_label="Clone",
                        left_code=left,
                        right_code=right,
                    ),
                    canonical_record(
                        pair_id="fixture/java/NonClone0",
                        condition="original",
                        expected_label="NonClone",
                        left_code="int other_left() { return 0; }\n",
                        right_code="int other_right() { return 1; }\n",
                    ),
                ],
            )
            output = root / "prompts"

            result = run_clone_detection_prompts(
                CloneDetectionRunConfig("fixture", "java", "original", original, output)
            )

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            records = [
                json.loads(line)
                for line in (output / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [record["metadata"] for record in records],
                [
                    {
                        "id": "fixture/java/Clone0",
                        "pair_id": "fixture/java/Clone0",
                        "dataset": "fixture",
                        "language": "java",
                        "condition": "original",
                        "expected_label": "Clone",
                    },
                    {
                        "id": "fixture/java/NonClone0",
                        "pair_id": "fixture/java/NonClone0",
                        "dataset": "fixture",
                        "language": "java",
                        "condition": "original",
                        "expected_label": "NonClone",
                    },
                ],
            )
            self.assertIn(left, records[0]["input"][1]["content"])
            self.assertIn(right, records[0]["input"][1]["content"])
            self.assertIn("// preserve this comment", records[0]["input"][1]["content"])

    def test_clone_detection_accepts_complete_original_with_source_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            write_variant(
                original,
                [canonical_record(
                    pair_id="fixture/java/Clone0",
                    condition="original",
                    expected_label="Clone",
                    left_code="int left() { return 0; }\n",
                    right_code="int right() { return 1; }\n",
                )],
                errors=[{
                    "source_id": "fixture/java/Clone1",
                    "operation": "build_original_method_pair",
                    "error_category": "parse_error",
                }],
                manifest_error_count=1,
                status="complete",
            )

            result = run_clone_detection_prompts(CloneDetectionRunConfig(
                "fixture", "java", "original", original, root / "prompts"
            ))

            self.assertEqual((result.success_count, result.error_count), (1, 0))

    def test_clone_detection_rejects_original_population_generation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            write_variant(
                original,
                [canonical_record(
                    pair_id="fixture/java/Clone0",
                    condition="original",
                    expected_label="Clone",
                    left_code="int left() { return 0; }\n",
                    right_code="int right() { return 1; }\n",
                )],
                errors=[{
                    "source_id": "fixture/java",
                    "operation": "build_constrained_nonclone_pairs",
                    "error_category": "nonclone_matching_error",
                }],
                manifest_error_count=1,
                status="complete",
            )
            output = root / "prompts"

            with self.assertRaisesRegex(
                CanonicalVariantError, "population generation errors"
            ):
                run_clone_detection_prompts(CloneDetectionRunConfig(
                    "fixture", "java", "original", original, output
                ))

            self.assertFalse(output.exists())

    def test_prompt_generation_rejects_incomplete_variant_before_publishing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    )
                ],
                status="failed",
            )
            output = root / "prompts"

            with self.assertRaisesRegex(ValueError, "manifest status must be complete"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, output)
                )

            self.assertFalse(output.exists())

    def test_prompt_generation_rejects_modified_variant_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / "mask"
            write_variant(
                mask,
                [
                    canonical_record(
                        pair_id="fixture/java/Clone0",
                        condition="mask",
                        expected_label="Clone",
                        left_code="int method_0() { return 0; }\n",
                        right_code="int method_1() { return 1; }\n",
                    )
                ],
            )
            manifest_path = mask / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["content_hash"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "content hash does not match"):
                run_method_naming_prompts(
                    MethodNamingRunConfig("fixture", "java", "mask", mask, root / "prompts")
                )


if __name__ == "__main__":
    unittest.main()
