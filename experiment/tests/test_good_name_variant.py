from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inference.adapters.runtime.config import LLM_GENERATION_CONFIG
from lib.artifacts import StepManifest, sha256_text
from lib.code import parse_methods as real_parse_methods
from lib.code import rename_method as real_rename_method
from lib.code.models import CodeOperationError
from lib.data import (
    CanonicalVariantError,
    MethodCodeRecord,
    MethodPairRecord,
    read_complete_variant_records,
    write_jsonl,
)
import rename.good_name.run as good_name_run
from rename.good_name.prompts import build_method_naming_record
from rename.good_name.results import GoodNameResultError, resolve_good_name_results
from rename.good_name.run import (
    GoodNameRunConfig,
    _verify_good_name_population,
    parse_args,
    run_good_name_variant,
)


METHOD_PAIR_SCHEMA = (
    Path(__file__).resolve().parents[1] / "schemas" / "method-pair-record-v1.json"
)


def canonical_record(
    pair_id: str,
    expected_label: str,
    methods: list[tuple[str, str, int]],
) -> dict[str, object]:
    dataset, language, suffix = pair_id.split("/", 2)
    return {
        "schema_version": "1.0",
        "record_id": f"{dataset}/{language}/mask/{suffix}",
        "pair_id": pair_id,
        "dataset": dataset,
        "language": language,
        "condition": "mask",
        "expected_label": expected_label,
        "methods": [
            {
                "index": index,
                "name": f"method_{index}",
                "code": code,
                "code_hash": sha256_text(code),
                "source_pair_id": source_pair_id,
                "source_method_index": source_method_index,
            }
            for index, (code, source_pair_id, source_method_index) in enumerate(methods)
        ],
        "transformation": {"kind": "mask"},
        "provenance": {"fixture": True},
    }


def write_mask_variant(directory: Path, records: list[dict[str, object]]) -> str:
    directory.mkdir(parents=True)
    records_path = directory / "records.jsonl"
    errors_path = directory / "errors.jsonl"
    write_jsonl(records_path, records, METHOD_PAIR_SCHEMA)
    write_jsonl(errors_path, [])
    records_text = records_path.read_text(encoding="utf-8")
    errors_text = errors_path.read_text(encoding="utf-8")
    manifest = StepManifest.create(
        step="dataset_variant_mask",
        configuration={"condition": "mask"},
        inputs={},
        outputs={"records.jsonl": records_text, "errors.jsonl": errors_text},
        counts={"success": len(records), "skip": 0, "error": 0},
        strategies={},
    )
    manifest.write(directory / "manifest.json")
    return manifest.to_dict()["content_hash"]


def result_record(prompt: dict[str, object], name: str) -> dict[str, object]:
    return {
        "text": name,
        "model_name": "fixture-model",
        "model_path": "fixture/path",
        "prompt": {"messages": prompt["input"]},
        "generation_config": LLM_GENERATION_CONFIG.to_dict(),
        "metadata": {"dataset_metadata": prompt["metadata"]},
    }


def population_record(
    record: dict[str, object], names: dict[str, str],
) -> MethodPairRecord:
    methods = tuple(
        MethodCodeRecord(
            index=method["index"],
            name=names[f"{method['source_pair_id']}::{method['source_method_index']}"],
            code=method["code"],
            code_hash=method["code_hash"],
            source_pair_id=method["source_pair_id"],
            source_method_index=method["source_method_index"],
        )
        for method in record["methods"]
    )
    return MethodPairRecord(
        record_id=str(record["record_id"]).replace("/mask/", "/good_name/"),
        pair_id=str(record["pair_id"]),
        dataset=str(record["dataset"]),
        language=str(record["language"]),
        condition="good_name",
        expected_label=str(record["expected_label"]),
        methods=(methods[0], methods[1]),
        transformation={"kind": "good_name"},
        provenance={"fixture": True},
    )


class GoodNameVariantTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clone = canonical_record(
            "fixture/java/Clone0",
            "Clone",
            [
                ("int method_0(int value) { return method_0(value - 1); }\n", "fixture/java/Clone0", 0),
                ("int method_1(int value) { return value + 1; }\n", "fixture/java/Clone0", 1),
            ],
        )
        self.nonclone = canonical_record(
            "fixture/java/NonClone0",
            "NonClone",
            [
                ("int method_1(int value) { return value + 1; }\n", "fixture/java/Clone0", 1),
                ("int method_0(int value) { return method_0(value - 1); }\n", "fixture/java/Clone0", 0),
            ],
        )

    def _prompts(self, manifest_hash: str) -> list[dict[str, object]]:
        return [
            build_method_naming_record(self.clone, method, manifest_hash).to_dict()
            for method in self.clone["methods"]
        ]

    def test_cli_defaults_dataset_output_to_good_name_variant_directory(self) -> None:
        with patch(
            "sys.argv",
            [
                "good-name",
                "--dataset", "scb",
                "--language", "java",
                "--mask-dir", "mask",
                "--results", "results.jsonl",
            ],
        ):
            args = parse_args()

        self.assertEqual(
            args.output_dir,
            Path("experiment/output/dataset_variants/good_name/scb/java"),
        )

    def test_resolver_rejects_strict_result_join_failures(self) -> None:
        cases = {
            "duplicate": lambda rows: [rows[0], rows[0], rows[1]],
            "missing": lambda rows: [rows[0]],
            "extra": lambda rows: [*rows, {**rows[1], "metadata": {"dataset_metadata": {**rows[1]["metadata"]["dataset_metadata"], "id": "fixture/java/Clone9::1", "source_pair_id": "fixture/java/Clone9"}}}],
            "wrong-task": lambda rows: [*rows[:1], {**rows[1], "prompt": {"messages": [{"role": "user", "content": "Are these clones?"}]}}],
            "wrong-dataset": lambda rows: [*rows[:1], {**rows[1], "metadata": {"dataset_metadata": {**rows[1]["metadata"]["dataset_metadata"], "dataset": "other"}}}],
            "wrong-condition": lambda rows: [*rows[:1], {**rows[1], "metadata": {"dataset_metadata": {**rows[1]["metadata"]["dataset_metadata"], "condition": "good_name"}}}],
            "wrong-language": lambda rows: [*rows[:1], {**rows[1], "metadata": {"dataset_metadata": {**rows[1]["metadata"]["dataset_metadata"], "language": "py"}}}],
            "invalid-name": lambda rows: [*rows[:1], {**rows[1], "text": "not a name"}],
            "mixed-model": lambda rows: [*rows[:1], {**rows[1], "model_name": "other-model"}],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_hash = write_mask_variant(root / "mask", [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            base_rows = [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")]
            for label, mutate in cases.items():
                with self.subTest(label=label):
                    path = root / f"{label}.jsonl"
                    write_jsonl(path, mutate(base_rows))
                    with self.assertRaises(GoodNameResultError):
                        resolve_good_name_results(
                            [self.clone, self.nonclone],
                            "fixture",
                            "java",
                            manifest_hash,
                            path,
                        )

    def test_applies_one_selected_method_at_a_time_and_reuses_clone_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            results_path = root / "results.jsonl"
            output = root / "good-name"
            write_jsonl(
                results_path,
                [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")],
            )
            with (
                patch.object(good_name_run, "parse_methods", wraps=real_parse_methods, create=True) as parse,
                patch.object(good_name_run, "rename_method", wraps=real_rename_method, create=True) as rename,
            ):
                run_good_name_variant(
                    GoodNameRunConfig("fixture", "java", mask, results_path, output)
                )
            records = [
                json.loads(line)
                for line in (output / "records.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(parse.call_count, 4)
        self.assertEqual(rename.call_count, 4)
        self.assertEqual([call.args[1] for call in rename.call_args_list], [
            "sumValues", "readValue", "readValue", "sumValues",
        ])
        self.assertEqual([record["pair_id"] for record in records], ["fixture/java/Clone0", "fixture/java/NonClone0"])
        self.assertEqual([record["expected_label"] for record in records], ["Clone", "NonClone"])
        self.assertEqual(
            [method["name"] for record in records for method in record["methods"]],
            ["sumValues", "readValue", "readValue", "sumValues"],
        )
        self.assertEqual(
            [method["source_method_index"] for record in records for method in record["methods"]],
            [0, 1, 1, 0],
        )

    def test_population_verifier_rejects_dropped_duplicate_or_modified_successes(self) -> None:
        names = {
            "fixture/java/Clone0::0": "sumValues",
            "fixture/java/Clone0::1": "readValue",
        }
        renamed = [
            population_record(self.clone, names),
            population_record(self.nonclone, names),
        ]
        changed_label = replace(renamed[0], expected_label="NonClone")
        changed_provenance = replace(
            renamed[0],
            methods=(
                replace(renamed[0].methods[0], source_method_index=1),
                renamed[0].methods[1],
            ),
        )
        cases = {
            "dropped": (renamed[:1], [], "missing output pair IDs"),
            "duplicated": ([*renamed, renamed[0]], [], "duplicate successful pair ID"),
            "changed-label": ([changed_label, renamed[1]], [], "expected_label changed"),
            "changed-provenance": ([changed_provenance, renamed[1]], [], "method provenance changed"),
        }

        for label, (successes, errors, message) in cases.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, message):
                    _verify_good_name_population([self.clone, self.nonclone], successes, errors)

    def test_population_verifier_requires_one_success_or_pair_error_per_input(self) -> None:
        names = {
            "fixture/java/Clone0::0": "sumValues",
            "fixture/java/Clone0::1": "readValue",
        }
        renamed = [
            population_record(self.clone, names),
            population_record(self.nonclone, names),
        ]
        pair_error = {
            "operation": "apply_good_name_pair",
            "pair_id": "fixture/java/NonClone0",
        }

        _verify_good_name_population([self.clone, self.nonclone], renamed[:1], [pair_error])
        with self.assertRaisesRegex(ValueError, "duplicate pair-level error pair ID"):
            _verify_good_name_population([self.clone, self.nonclone], renamed[:1], [pair_error, pair_error])
        with self.assertRaisesRegex(ValueError, "unexpected output pair IDs"):
            _verify_good_name_population(
                [self.clone, self.nonclone],
                renamed[:1],
                [{**pair_error, "pair_id": "fixture/java/NonClone9"}],
            )

    def test_writes_complete_population_and_analysis_views(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            results_path = root / "results.jsonl"
            write_jsonl(
                results_path,
                [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")],
            )
            output = root / "good-name"

            result = run_good_name_variant(
                GoodNameRunConfig("fixture", "java", mask, results_path, output)
            )

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            records = [json.loads(line) for line in (output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["pair_id"] for record in records], ["fixture/java/Clone0", "fixture/java/NonClone0"])
            self.assertEqual([record["expected_label"] for record in records], ["Clone", "NonClone"])
            self.assertTrue(all(record["condition"] == "good_name" for record in records))
            self.assertEqual(
                [method["source_pair_id"] for record in records for method in record["methods"]],
                ["fixture/java/Clone0"] * 4,
            )
            method_rows = [json.loads(line) for line in (output / "method_names/java.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["method_id"] for row in method_rows], ["fixture/java/Clone0::0", "fixture/java/Clone0::1"])
            mappings = [json.loads(line) for line in (output / "mappings/java.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["source_id"] for row in mappings], ["fixture/java/Clone0", "fixture/java/NonClone0"])
            self.assertTrue(all([item["masked"] for item in row["renames"]] == ["method_0", "method_1"] for row in mappings))
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["counts"], {"success": 2, "skip": 0, "error": 0})
            self.assertEqual(manifest["configuration"]["model_name"], "fixture-model")
            self.assertEqual(manifest["configuration"]["model_path"], "fixture/path")

    def test_duplicate_and_missing_results_publish_failed_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            rows = [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")]
            cases = {
                "duplicate": [rows[0], rows[0], rows[1]],
                "missing": [rows[0]],
            }
            for label, result_rows in cases.items():
                with self.subTest(label=label):
                    results_path = root / f"{label}.jsonl"
                    output = root / label
                    write_jsonl(results_path, result_rows)

                    result = run_good_name_variant(
                        GoodNameRunConfig("fixture", "java", mask, results_path, output)
                    )

                    self.assertEqual((result.success_count, result.error_count), (0, 1))
                    self.assertEqual((output / "records.jsonl").read_text(encoding="utf-8"), "")
                    errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(errors[0]["operation"], "resolve_good_name_results")
                    self.assertEqual(errors[0]["error_category"], "result_join_error")
                    self.assertEqual(errors[0]["error_type"], "GoodNameResultError")
                    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["status"], "failed")
                    self.assertEqual(manifest["counts"], {"success": 0, "skip": 0, "error": 1})
                    with self.assertRaisesRegex(ValueError, "status must be complete"):
                        read_complete_variant_records(output, "fixture", "java", "good_name")

    def test_malformed_result_jsonl_publishes_input_artifact_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_variant(mask, [self.clone, self.nonclone])
            results_path = root / "results.jsonl"
            results_path.write_text("not JSON\n", encoding="utf-8")
            output = root / "good-name"

            result = run_good_name_variant(
                GoodNameRunConfig("fixture", "java", mask, results_path, output)
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errors[0]["operation"], "resolve_good_name_results")
            self.assertEqual(errors[0]["error_category"], "input_artifact_error")
            self.assertEqual(errors[0]["error_type"], "JsonlValidationError")

    def test_malformed_mask_manifest_preserves_concrete_input_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_variant(mask, [self.clone, self.nonclone])
            (mask / "manifest.json").write_text("not JSON\n", encoding="utf-8")
            results_path = root / "results.jsonl"
            output = root / "good-name"

            with self.assertRaises(CanonicalVariantError):
                read_complete_variant_records(mask, "fixture", "java", "mask")
            result = run_good_name_variant(
                GoodNameRunConfig("fixture", "java", mask, results_path, output)
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errors[0]["error_category"], "input_artifact_error")
            self.assertEqual(errors[0]["error_type"], "CanonicalVariantError")
            self.assertEqual(errors[0]["cause_type"], "JSONDecodeError")
            self.assertIn(str(mask / "manifest.json"), errors[0]["error"])
            self.assertIn("Expecting value", errors[0]["cause"])

    def test_unresolved_nonclone_provenance_publishes_failed_artifact_before_rename(self) -> None:
        unresolved_nonclone = canonical_record(
            "fixture/java/NonClone0",
            "NonClone",
            [
                ("int method_0(int value) { return value; }\n", "fixture/java/Clone9", 0),
                ("int method_1(int value) { return value; }\n", "fixture/java/Clone9", 1),
            ],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, unresolved_nonclone])
            prompts = self._prompts(manifest_hash)
            results_path = root / "results.jsonl"
            output = root / "good-name"
            write_jsonl(
                results_path,
                [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")],
            )

            with patch.object(good_name_run, "rename_method", create=True) as rename:
                result = run_good_name_variant(
                    GoodNameRunConfig("fixture", "java", mask, results_path, output)
                )

            self.assertEqual((result.success_count, result.error_count), (0, 2))
            rename.assert_not_called()
            errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([error["method_id"] for error in errors], ["fixture/java/Clone9::0", "fixture/java/Clone9::1"])
            self.assertTrue(all(error["operation"] == "validate_good_name_provenance" for error in errors))
            self.assertTrue(all(error["error_category"] == "missing_good_name_provenance" for error in errors))
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["counts"], {"success": 0, "skip": 0, "error": 2})

    def test_pair_rename_failure_preserves_other_pair_and_failed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            results_path = root / "results.jsonl"
            output = root / "good-name"
            write_jsonl(
                results_path,
                [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")],
            )
            call_count = 0

            def rename_one(parsed: object, replacement: str) -> object:
                nonlocal call_count
                call_count += 1
                if call_count == 3:
                    raise CodeOperationError("parse_error", "fixture rename failure")
                return real_rename_method(parsed, replacement)

            with patch.object(good_name_run, "rename_method", side_effect=rename_one, create=True):
                result = run_good_name_variant(
                    GoodNameRunConfig("fixture", "java", mask, results_path, output)
                )

            self.assertEqual((result.success_count, result.error_count), (1, 1))
            records = [json.loads(line) for line in (output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["pair_id"] for record in records], ["fixture/java/Clone0"])
            errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errors[0]["operation"], "apply_good_name_pair")
            self.assertEqual(errors[0]["pair_id"], "fixture/java/NonClone0")
            self.assertEqual(errors[0]["method_id"], "fixture/java/Clone0::1")
            self.assertEqual(errors[0]["method_index"], 0)
            self.assertEqual(errors[0]["error_category"], "parse_error")
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["counts"], {"success": 1, "skip": 0, "error": 1})
            self.assertEqual(
                [record["pair_id"] for record in records] + [error["pair_id"] for error in errors],
                [self.clone["pair_id"], self.nonclone["pair_id"]],
            )

    def test_unexpected_pair_programmer_error_propagates_without_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            results_path = root / "results.jsonl"
            output = root / "good-name"
            write_jsonl(
                results_path,
                [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")],
            )

            with patch.object(
                good_name_run, "rename_method", side_effect=TypeError("fixture bug"), create=True
            ):
                with self.assertRaisesRegex(TypeError, "fixture bug"):
                    run_good_name_variant(
                        GoodNameRunConfig("fixture", "java", mask, results_path, output)
                    )

            self.assertFalse(output.exists())

    def test_unexpected_stage_programmer_error_propagates_without_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "good-name"

            with patch(
                "rename.good_name.run.read_complete_variant_records",
                side_effect=AssertionError("fixture bug"),
            ):
                with self.assertRaisesRegex(AssertionError, "fixture bug"):
                    run_good_name_variant(
                        GoodNameRunConfig(
                            "fixture",
                            "java",
                            root / "mask",
                            root / "results.jsonl",
                            output,
                        )
                    )

            self.assertFalse(output.exists())

    def test_unexpected_result_value_error_propagates_without_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            manifest_hash = write_mask_variant(mask, [self.clone, self.nonclone])
            prompts = self._prompts(manifest_hash)
            results_path = root / "results.jsonl"
            output = root / "good-name"
            write_jsonl(
                results_path,
                [result_record(prompts[0], "sumValues"), result_record(prompts[1], "readValue")],
            )

            with patch(
                "rename.good_name.run.resolve_good_name_results",
                side_effect=ValueError("fixture bug"),
            ):
                with self.assertRaisesRegex(ValueError, "fixture bug"):
                    run_good_name_variant(
                        GoodNameRunConfig("fixture", "java", mask, results_path, output)
                    )

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
