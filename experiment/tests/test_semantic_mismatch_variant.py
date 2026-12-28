from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lib.artifacts import StepManifest, sha256_json, sha256_text
from lib.code import CodeOperationError, parse_methods as real_parse_methods
from lib.code import rename_method as real_rename_method
from lib.data import write_jsonl
from rename.good_name.embedding_artifacts import read_complete_name_pool_input
from rename.semantic_mismatch_name.selection_artifacts import (
    SemanticMismatchSelectionError,
    read_complete_semantic_mismatch_selection,
)
from rename.semantic_mismatch_name.selection_run import (
    SemanticMismatchSelectionConfig,
    build_cosine_similarity_matrix,
    run_semantic_mismatch_selection,
)
from rename.semantic_mismatch_name.select import cosine
import rename.semantic_mismatch_name.variant_run as semantic_variant_run
from rename.semantic_mismatch_name.variant_run import (
    SemanticMismatchApplyConfig,
    run_semantic_mismatch_apply,
)


def canonical_record(
    pair_id: str,
    expected_label: str,
    methods: list[tuple[str, str, int]],
) -> dict[str, object]:
    dataset, language, source_id = pair_id.split("/", 2)
    return {
        "schema_version": "1.0",
        "record_id": f"{dataset}/{language}/mask/{source_id}",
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


def write_mask_artifact(directory: Path, records: list[dict[str, object]]) -> str:
    directory.mkdir(parents=True)
    records_path = directory / "records.jsonl"
    errors_path = directory / "errors.jsonl"
    write_jsonl(records_path, records)
    write_jsonl(errors_path, [])
    manifest = StepManifest.create(
        step="dataset_variant_mask",
        configuration={"condition": "mask"},
        inputs={},
        outputs={
            "records.jsonl": records_path.read_text(encoding="utf-8"),
            "errors.jsonl": errors_path.read_text(encoding="utf-8"),
        },
        counts={"success": len(records), "skip": 0, "error": 0},
        strategies={},
    )
    manifest.write(directory / "manifest.json")
    return manifest.to_dict()["content_hash"]


def resign_output(
    directory: Path, relative_path: str, *, method_ids: list[str] | None = None,
) -> None:
    target = directory / relative_path
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][relative_path] = sha256_text(target.read_text(encoding="utf-8"))
    if method_ids is not None:
        manifest["configuration"]["method_ids_hash"] = sha256_json(method_ids)
    stable_names = (
        "schema_version", "step", "status", "configuration", "inputs", "outputs",
        "counts", "strategies", "dependencies",
    )
    manifest["content_hash"] = sha256_json(
        {name: manifest[name] for name in stable_names}
    )
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )


def method_row(method_id: str, good_name: str) -> dict[str, object]:
    source_pair_id, source_method_index = method_id.rsplit("::", 1)
    return {
        "method_id": method_id,
        "source_pair_id": source_pair_id,
        "source_method_index": int(source_method_index),
        "good_name": good_name,
        "model_name": "name-model",
        "model_path": "name/path",
    }


def write_name_pool_artifact(
    directory: Path,
    rows: list[dict[str, object]],
    *,
    embeddings: dict[str, list[float]] | None = None,
    embedding_model: str = "embedding-model",
) -> str:
    directory.mkdir(parents=True)
    language = "java"
    names = sorted({str(row["good_name"]) for row in rows})
    vectors = embeddings or {
        name: [1.0 if index == 0 else -1.0, 0.0]
        for index, name in enumerate(names)
    }
    unique_rows = [
        {
            "name": name,
            "count": sum(row["good_name"] == name for row in rows),
            "method_ids": sorted(
                str(row["method_id"]) for row in rows if row["good_name"] == name
            ),
        }
        for name in names
    ]
    embedding_rows = [
        {
            "name": name,
            "model": embedding_model,
            "embedding": vector,
            "norm": sum(value * value for value in vector) ** 0.5,
            "count": next(row["count"] for row in unique_rows if row["name"] == name),
            "method_ids": next(row["method_ids"] for row in unique_rows if row["name"] == name),
        }
        for name, vector in sorted(vectors.items())
    ]
    method_embedding_rows = [
        {
            "method_id": method["method_id"],
            "source_pair_id": method["source_pair_id"],
            "source_method_index": method["source_method_index"],
            "good_name": method["good_name"],
            "embedding_name": method["good_name"],
            "embedding_model": embedding_model if method["good_name"] in vectors else None,
            "embedding_norm": next(
                (embedding["norm"] for embedding in embedding_rows if embedding["name"] == method["good_name"]),
                None,
            ),
            "embedding_file": "name_embeddings/java.jsonl",
            "has_embedding": method["good_name"] in vectors,
        }
        for method in rows
    ]
    paths = {
        "method_names/java.jsonl": directory / "method_names/java.jsonl",
        "unique_names/java.jsonl": directory / "unique_names/java.jsonl",
        "name_embeddings/java.jsonl": directory / "name_embeddings/java.jsonl",
        "method_name_embeddings/java.jsonl": directory / "method_name_embeddings/java.jsonl",
        "errors.jsonl": directory / "errors.jsonl",
    }
    write_jsonl(paths["method_names/java.jsonl"], rows)
    write_jsonl(paths["unique_names/java.jsonl"], unique_rows)
    write_jsonl(paths["name_embeddings/java.jsonl"], embedding_rows)
    write_jsonl(paths["method_name_embeddings/java.jsonl"], method_embedding_rows)
    write_jsonl(paths["errors.jsonl"], [])
    manifest = StepManifest.create(
        step="good_name_embeddings",
        configuration={
            "dataset": "fixture",
            "language": language,
            "condition": "good_name",
            "embedding_model": embedding_model,
            "dimension": 2,
        },
        inputs={},
        outputs={key: path.read_text(encoding="utf-8") for key, path in paths.items()},
        counts={"success": len(embedding_rows), "skip": 0, "error": 0},
        strategies={},
    )
    manifest.write(directory / "manifest.json")
    return manifest.to_dict()["content_hash"]


class SemanticMismatchVariantTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clone = canonical_record(
            "fixture/java/Clone0",
            "Clone",
            [
                ("int method_0(int value) { return value; }\n", "fixture/java/Clone0", 0),
                ("int method_1(int value) { return value + 1; }\n", "fixture/java/Clone0", 1),
            ],
        )
        self.nonclone = canonical_record(
            "fixture/java/NonClone0",
            "NonClone",
            [
                ("int method_0(int value) { return value + 1; }\n", "fixture/java/Clone0", 1),
                ("int method_1(int value) { return value; }\n", "fixture/java/Clone0", 0),
            ],
        )
        self.method_rows = [
            method_row("fixture/java/Clone0::0", "readValue"),
            method_row("fixture/java/Clone0::1", "writeValue"),
        ]

    def test_selection_is_deterministic_and_records_default_usage_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            rows = self.method_rows * 2
            rows[2] = method_row("fixture/java/Clone1::0", "readValue")
            rows[3] = method_row("fixture/java/Clone1::1", "writeValue")
            write_name_pool_artifact(pool, rows)
            output = root / "selection"

            result = run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig(
                    "fixture", "java", "embedding-model", pool, output, seed=7
                )
            )

            self.assertEqual((result.success_count, result.error_count), (4, 0))
            selections = [
                json.loads(line)
                for line in (output / "semantic_mismatch_names/java.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [row["method_id"] for row in selections],
                ["fixture/java/Clone0::0", "fixture/java/Clone0::1", "fixture/java/Clone1::0", "fixture/java/Clone1::1"],
            )
            self.assertEqual([row["semantic_mismatch_name"] for row in selections], ["writeValue", "readValue", "writeValue", "readValue"])
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["step"], "semantic_mismatch_name_selection")
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["counts"], {"success": 4, "skip": 0, "error": 0})
            self.assertEqual(manifest["configuration"]["seed"], 7)
            self.assertEqual(manifest["configuration"]["bottom_fraction"], 0.25)
            self.assertEqual(manifest["configuration"]["max_name_uses"], 2)
            self.assertEqual(manifest["configuration"]["embedding_model"], "embedding-model")
            self.assertEqual(manifest["configuration"]["dimension"], 2)
            self.assertEqual(manifest["configuration"]["similarity_backend"], "numpy_matrix")
            self.assertEqual(manifest["configuration"]["similarity_dtype"], "float64")
            self.assertIsInstance(manifest["configuration"]["numpy_version"], str)
            self.assertEqual(manifest["configuration"]["method_ids_hash"], sha256_json(sorted(row["method_id"] for row in rows)))

    def test_numpy_similarity_matrix_matches_scalar_cosine_in_name_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            rows = [
                method_row("fixture/java/Clone0::0", "alphaName"),
                method_row("fixture/java/Clone0::1", "betaName"),
                method_row("fixture/java/Clone1::0", "gammaName"),
            ]
            vectors = {
                "alphaName": [1.0, 2.0],
                "betaName": [-2.0, 1.0],
                "gammaName": [0.25, -0.5],
            }
            write_name_pool_artifact(pool, rows, embeddings=vectors)
            name_pool = read_complete_name_pool_input(
                pool, "fixture", "java", "embedding-model"
            )

            matrix = build_cosine_similarity_matrix(name_pool)

            self.assertEqual(matrix.names, tuple(sorted(vectors)))
            self.assertEqual(matrix.values.dtype.name, "float64")
            for own_name in matrix.names:
                similarities = matrix.similarities_for(own_name)
                self.assertEqual(tuple(similarities), matrix.names)
                for candidate_name in matrix.names:
                    self.assertAlmostEqual(
                        similarities[candidate_name],
                        cosine(vectors[own_name], vectors[candidate_name]),
                        places=14,
                    )

    def test_selection_rejects_missing_zero_or_wrong_embeddings(self) -> None:
        cases = {
            "missing": {"readValue": [1.0, 0.0]},
            "zero": {"readValue": [0.0, 0.0], "writeValue": [-1.0, 0.0]},
        }
        for label, embeddings in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows, embeddings=embeddings)
                output = root / "selection"
                result = run_semantic_mismatch_selection(
                    SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, output)
                )
                self.assertEqual((result.success_count, result.error_count), (0, 1))
                error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(error["error_category"], "name_pool_input_validation_error")
                self.assertEqual(json.loads((output / "manifest.json").read_text(encoding="utf-8"))["status"], "failed")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows, embedding_model="other-model")
            output = root / "selection"
            result = run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, output)
            )
            self.assertEqual((result.success_count, result.error_count), (0, 1))
            error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["error_category"], "name_pool_input_validation_error")

    def test_selection_records_no_eligible_candidate_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            rows = [
                method_row("fixture/java/Clone0::0", "readValue"),
                method_row("fixture/java/Clone0::1", "readValue"),
                method_row("fixture/java/Clone1::0", "writeValue"),
            ]
            write_name_pool_artifact(pool, rows)
            output = root / "selection"
            result = run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig(
                    "fixture", "java", "embedding-model", pool, output, max_name_uses=1
                )
            )
            self.assertEqual((result.success_count, result.error_count), (2, 1))
            errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errors[0]["method_id"], "fixture/java/Clone0::1")
            self.assertEqual(errors[0]["error_category"], "no_eligible_candidate")
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")

    def test_apply_reuses_clone_selection_for_nonclone_and_preserves_population(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            selection = root / "selection"
            run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
            )
            output = root / "semantic-mismatch"

            result = run_semantic_mismatch_apply(
                SemanticMismatchApplyConfig("fixture", "java", "embedding-model", mask, selection, output)
            )

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            records = [json.loads(line) for line in (output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["pair_id"] for record in records], ["fixture/java/Clone0", "fixture/java/NonClone0"])
            self.assertEqual([record["expected_label"] for record in records], ["Clone", "NonClone"])
            self.assertEqual([method["name"] for record in records for method in record["methods"]], ["writeValue", "readValue", "readValue", "writeValue"])
            mappings = [json.loads(line) for line in (output / "mappings/java.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["source_id"] for row in mappings], ["fixture/java/Clone0", "fixture/java/NonClone0"])
            self.assertTrue(all([entry["masked"] for entry in row["renames"]] == ["method_0", "method_1"] for row in mappings))
            self.assertTrue(all(set(entry) == {"masked", "good_name", "semantic_mismatch_name"} for row in mappings for entry in row["renames"]))

    def test_apply_selects_each_replacement_before_one_method_parse_and_rename(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            selection = root / "selection"
            run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
            )
            output = root / "semantic-mismatch"

            with (
                patch.object(
                    semantic_variant_run, "parse_methods", wraps=real_parse_methods, create=True
                ) as parse,
                patch.object(
                    semantic_variant_run, "rename_method", wraps=real_rename_method, create=True
                ) as rename,
            ):
                result = run_semantic_mismatch_apply(
                    SemanticMismatchApplyConfig(
                        "fixture", "java", "embedding-model", mask, selection, output
                    )
                )

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            self.assertEqual(parse.call_count, 4)
            self.assertEqual(rename.call_count, 4)
            self.assertEqual(
                [call.args[1] for call in rename.call_args_list],
                ["writeValue", "readValue", "readValue", "writeValue"],
            )

    def test_apply_rejects_missing_duplicate_or_extra_selection_ids(self) -> None:
        for label in ("missing", "duplicate", "extra"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                mask = root / "mask"
                write_mask_artifact(mask, [self.clone, self.nonclone])
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows)
                selection = root / "selection"
                run_semantic_mismatch_selection(
                    SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
                )
                selection_path = selection / "semantic_mismatch_names/java.jsonl"
                rows = [json.loads(line) for line in selection_path.read_text(encoding="utf-8").splitlines()]
                if label == "missing":
                    rows.pop()
                elif label == "duplicate":
                    rows.append(rows[0])
                else:
                    rows.append({
                        **rows[-1],
                        "method_id": "fixture/java/Clone9::0",
                        "source_pair_id": "fixture/java/Clone9",
                        "source_method_index": 0,
                    })
                rows.sort(key=lambda row: row["method_id"])
                write_jsonl(selection_path, rows)
                manifest_path = selection / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["outputs"]["semantic_mismatch_names/java.jsonl"] = sha256_text(
                    selection_path.read_text(encoding="utf-8")
                )
                manifest["counts"]["success"] = len(rows)
                manifest["configuration"]["method_ids_hash"] = sha256_json(
                    [row["method_id"] for row in rows]
                )
                stable_names = (
                    "schema_version", "step", "status", "configuration", "inputs", "outputs",
                    "counts", "strategies", "dependencies",
                )
                manifest["content_hash"] = sha256_json({name: manifest[name] for name in stable_names})
                manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
                output = root / "semantic-mismatch"
                result = run_semantic_mismatch_apply(
                    SemanticMismatchApplyConfig("fixture", "java", "embedding-model", mask, selection, output)
                )
                self.assertEqual((result.success_count, result.error_count), (0, 1))
                error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(error["operation"], "read_complete_semantic_mismatch_selection")
                self.assertEqual(error["error_category"], "selection_input_validation_error")

    def test_apply_records_pair_error_without_dropping_other_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            selection = root / "selection"
            run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
            )
            output = root / "semantic-mismatch"

            call_count = 0

            def rename_one(parsed: object, replacement: str) -> object:
                nonlocal call_count
                call_count += 1
                if call_count == 3:
                    raise CodeOperationError("parse_error", "fixture rename failure")
                return real_rename_method(parsed, replacement)

            with patch.object(
                semantic_variant_run, "rename_method", side_effect=rename_one, create=True
            ):
                result = run_semantic_mismatch_apply(
                    SemanticMismatchApplyConfig("fixture", "java", "embedding-model", mask, selection, output)
                )

            self.assertEqual((result.success_count, result.error_count), (1, 1))
            errors = [json.loads(line) for line in (output / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errors[0]["operation"], "apply_semantic_mismatch_name_pair")
            self.assertEqual(errors[0]["pair_id"], "fixture/java/NonClone0")
            self.assertEqual(errors[0]["method_id"], "fixture/java/Clone0::1")
            self.assertEqual(errors[0]["method_index"], 0)
            self.assertEqual(errors[0]["error_category"], "parse_error")
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"], {"success": 1, "skip": 0, "error": 1})

    def test_apply_propagates_unexpected_value_error_without_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            selection = root / "selection"
            run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
            )
            output = root / "semantic-mismatch"

            with patch.object(
                semantic_variant_run,
                "rename_method",
                side_effect=ValueError("fixture apply bug"),
                create=True,
            ):
                with self.assertRaisesRegex(ValueError, "fixture apply bug"):
                    run_semantic_mismatch_apply(
                        SemanticMismatchApplyConfig(
                            "fixture", "java", "embedding-model", mask, selection, output
                        )
                    )

            self.assertFalse(output.exists())

    def test_selection_propagates_unexpected_programmer_errors(self) -> None:
        for error_type in (ValueError, TypeError, AssertionError):
            with self.subTest(error_type=error_type), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows)
                output = root / "selection"

                with patch(
                    "rename.semantic_mismatch_name.selection_run.build_cosine_similarity_matrix",
                    side_effect=error_type("fixture bug"),
                ):
                    with self.assertRaisesRegex(error_type, "fixture bug"):
                        run_semantic_mismatch_selection(
                            SemanticMismatchSelectionConfig(
                                "fixture", "java", "embedding-model", pool, output
                            )
                        )

                self.assertFalse(output.exists())

    def test_selection_rejects_non_protocol_config_values_before_writing(self) -> None:
        invalid = (
            ("dataset", ""),
            ("language", None),
            ("embedding_model", ""),
            ("seed", True),
            ("seed", 0.5),
            ("bottom_fraction", True),
            ("bottom_fraction", float("nan")),
            ("max_name_uses", True),
            ("max_name_uses", 0),
        )
        for field, value in invalid:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows)
                output = root / "selection"
                config = replace(
                    SemanticMismatchSelectionConfig(
                        "fixture", "java", "embedding-model", pool, output
                    ),
                    **{field: value},
                )

                with self.assertRaises(ValueError):
                    run_semantic_mismatch_selection(config)

                self.assertFalse(output.exists())

    def test_partial_selection_failure_is_seeded_and_never_overuses_names(self) -> None:
        rows = [
            method_row("fixture/java/Clone0::0", "alpha"),
            method_row("fixture/java/Clone0::1", "beta"),
            method_row("fixture/java/Clone1::0", "alpha"),
            method_row("fixture/java/Clone1::1", "gamma"),
        ]
        embeddings = {
            "alpha": [1.0, 0.0],
            "beta": [-1.0, 0.0],
            "gamma": [-1.0, 0.0],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            write_name_pool_artifact(pool, rows, embeddings=embeddings)
            first = root / "first"
            second = root / "second"
            config = SemanticMismatchSelectionConfig(
                "fixture", "java", "embedding-model", pool, first, seed=11, max_name_uses=1
            )

            first_result = run_semantic_mismatch_selection(config)
            second_result = run_semantic_mismatch_selection(replace(config, output_dir=second))

            self.assertEqual((first_result.success_count, first_result.error_count), (3, 1))
            self.assertEqual(
                (first / "semantic_mismatch_names/java.jsonl").read_text(encoding="utf-8"),
                (second / "semantic_mismatch_names/java.jsonl").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                (first / "errors.jsonl").read_text(encoding="utf-8"),
                (second / "errors.jsonl").read_text(encoding="utf-8"),
            )
            selected = [
                json.loads(line)
                for line in (first / "semantic_mismatch_names/java.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(all(count <= 1 for count in Counter(
                row["semantic_mismatch_name"] for row in selected
            ).values()))
            error = json.loads((first / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["method_id"], "fixture/java/Clone1::1")

    def test_apply_rejects_mask_with_noncanonical_method_name_as_stage_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            records_path = mask / "records.jsonl"
            records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
            records[0]["methods"][0]["name"] = "not_masked"
            write_jsonl(records_path, records)
            resign_output(mask, "records.jsonl")
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            selection = root / "selection"
            run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
            )
            output = root / "semantic-mismatch"

            result = run_semantic_mismatch_apply(
                SemanticMismatchApplyConfig("fixture", "java", "embedding-model", mask, selection, output)
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["operation"], "read_complete_mask_variant")
            self.assertEqual(error["error_category"], "mask_validation_error")
            self.assertIn("not_masked", error["error"])
            self.assertIn("fixture/java/mask/Clone0", error["error"])

    def test_apply_stage_error_preserves_mask_manifest_json_root_cause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            manifest_path = mask / "manifest.json"
            manifest_path.write_text("not JSON\n", encoding="utf-8")
            output = root / "semantic-mismatch"

            result = run_semantic_mismatch_apply(
                SemanticMismatchApplyConfig(
                    "fixture", "java", "embedding-model", mask, root / "selection", output
                )
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["error_type"], "CanonicalVariantError")
            self.assertEqual(error["cause_type"], "JSONDecodeError")
            self.assertIn(str(manifest_path), error["error"])
            self.assertIn("Expecting value", error["cause"])

    def test_complete_selection_reader_rejects_empty_or_wrong_prefix_source_pair_id(self) -> None:
        for source_pair_id in ("", "other/java/Clone0"):
            with self.subTest(source_pair_id=source_pair_id), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows)
                selection = root / "selection"
                run_semantic_mismatch_selection(
                    SemanticMismatchSelectionConfig(
                        "fixture", "java", "embedding-model", pool, selection
                    )
                )
                names_path = selection / "semantic_mismatch_names/java.jsonl"
                rows = [
                    json.loads(line)
                    for line in names_path.read_text(encoding="utf-8").splitlines()
                ]
                rows[0]["source_pair_id"] = source_pair_id
                rows[0]["method_id"] = f"{source_pair_id}::{rows[0]['source_method_index']}"
                rows.sort(key=lambda row: row["method_id"])
                write_jsonl(names_path, rows)
                resign_output(
                    selection,
                    "semantic_mismatch_names/java.jsonl",
                    method_ids=[row["method_id"] for row in rows],
                )

                with self.assertRaisesRegex(
                    SemanticMismatchSelectionError, "source_pair_id"
                ):
                    read_complete_semantic_mismatch_selection(
                        selection, "fixture", "java", "embedding-model"
                    )

    def test_selection_stage_error_preserves_name_pool_json_root_cause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            method_names_path = pool / "method_names/java.jsonl"
            method_names_path.write_text("not JSON\n", encoding="utf-8")
            resign_output(pool, "method_names/java.jsonl")
            output = root / "selection"

            result = run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig(
                    "fixture", "java", "embedding-model", pool, output
                )
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["error_type"], "NameEmbeddingProtocolError")
            self.assertEqual(error["cause_type"], "JsonlValidationError")
            self.assertIn(str(method_names_path), error["cause"])

    def test_apply_stage_error_preserves_selection_json_root_cause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root / "mask"
            write_mask_artifact(mask, [self.clone, self.nonclone])
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            selection = root / "selection"
            run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, selection)
            )
            names_path = selection / "semantic_mismatch_names/java.jsonl"
            names_path.write_text("not JSON\n", encoding="utf-8")
            resign_output(selection, "semantic_mismatch_names/java.jsonl")
            output = root / "semantic-mismatch"

            result = run_semantic_mismatch_apply(
                SemanticMismatchApplyConfig(
                    "fixture", "java", "embedding-model", mask, selection, output
                )
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["error_type"], "SemanticMismatchSelectionError")
            self.assertEqual(error["cause_type"], "JsonlValidationError")
            self.assertIn(str(names_path), error["cause"])

    def test_selection_rejects_method_embedding_identity_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = root / "name-pool"
            write_name_pool_artifact(pool, self.method_rows)
            method_embeddings_path = pool / "method_name_embeddings/java.jsonl"
            rows = [json.loads(line) for line in method_embeddings_path.read_text(encoding="utf-8").splitlines()]
            rows[0]["embedding_norm"] = 99.0
            write_jsonl(method_embeddings_path, rows)
            manifest_path = pool / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["outputs"]["method_name_embeddings/java.jsonl"] = sha256_text(
                method_embeddings_path.read_text(encoding="utf-8")
            )
            stable_names = (
                "schema_version", "step", "status", "configuration", "inputs", "outputs",
                "counts", "strategies", "dependencies",
            )
            manifest["content_hash"] = sha256_json({name: manifest[name] for name in stable_names})
            manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
            output = root / "selection"

            result = run_semantic_mismatch_selection(
                SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, output)
            )

            self.assertEqual((result.success_count, result.error_count), (0, 1))
            error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(error["error_category"], "name_pool_input_validation_error")

    def test_selection_rejects_exact_name_pool_identity_mismatches(self) -> None:
        cases = (
            ("name_embeddings/java.jsonl", "count", 9),
            ("name_embeddings/java.jsonl", "method_ids", ["fixture/java/Clone9::0"]),
            ("method_name_embeddings/java.jsonl", "has_embedding", False),
            ("method_name_embeddings/java.jsonl", "embedding_name", "otherName"),
        )
        for relative_path, field, value in cases:
            with self.subTest(relative_path=relative_path, field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows)
                target = pool / relative_path
                rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
                rows[0][field] = value
                write_jsonl(target, rows)
                manifest_path = pool / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["outputs"][relative_path] = sha256_text(target.read_text(encoding="utf-8"))
                stable_names = (
                    "schema_version", "step", "status", "configuration", "inputs", "outputs",
                    "counts", "strategies", "dependencies",
                )
                manifest["content_hash"] = sha256_json({name: manifest[name] for name in stable_names})
                manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
                output = root / "selection"

                result = run_semantic_mismatch_selection(
                    SemanticMismatchSelectionConfig("fixture", "java", "embedding-model", pool, output)
                )

                self.assertEqual((result.success_count, result.error_count), (0, 1))
                self.assertEqual(
                    json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))["error_category"],
                    "name_pool_input_validation_error",
                )

    def test_selection_rejects_boolean_method_embedding_identity_and_norm(self) -> None:
        cases = (("source_method_index", True, 1), ("embedding_norm", True, 0))
        for field, value, row_index in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pool = root / "name-pool"
                write_name_pool_artifact(pool, self.method_rows)
                target = pool / "method_name_embeddings/java.jsonl"
                rows = [
                    json.loads(line)
                    for line in target.read_text(encoding="utf-8").splitlines()
                ]
                rows[row_index][field] = value
                write_jsonl(target, rows)
                resign_output(pool, "method_name_embeddings/java.jsonl")
                output = root / "selection"

                result = run_semantic_mismatch_selection(
                    SemanticMismatchSelectionConfig(
                        "fixture", "java", "embedding-model", pool, output
                    )
                )

                self.assertEqual((result.success_count, result.error_count), (0, 1))
                error = json.loads((output / "errors.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(error["error_category"], "name_pool_input_validation_error")
                self.assertIn("invalid typed identity", error["error"])


if __name__ == "__main__":
    unittest.main()
