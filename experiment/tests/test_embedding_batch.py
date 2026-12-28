from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from lib.artifacts import StepManifest, sha256_text
from lib.data import write_jsonl
from rename.good_name.embedding_artifacts import (
    NameEmbeddingConfig,
    NameEmbeddingProtocolError,
    read_complete_name_pool_input,
)
from rename.good_name.embedding_batch_core import (
    merge_embedding_batch,
    prepare_embedding_batch,
    validate_prepared_embedding_batch,
)
from rename.good_name import embedding_batch_cli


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


def write_good_name_artifact(
    directory: Path,
    names: tuple[str, str],
) -> None:
    directory.mkdir(parents=True)
    records_path = directory / "records.jsonl"
    errors_path = directory / "errors.jsonl"
    method_names_path = directory / "method_names/java.jsonl"
    rows = [
        method_row(f"fixture/java/Clone0::{index}", name)
        for index, name in enumerate(names)
    ]
    records = [{
        "schema_version": "1.0",
        "record_id": "fixture/java/good_name/Clone0",
        "pair_id": "fixture/java/Clone0",
        "dataset": "fixture",
        "language": "java",
        "condition": "good_name",
        "expected_label": "Clone",
        "methods": [
            {
                "index": index,
                "name": name,
                "code": f"int {name}() {{ return {index}; }}\n",
                "code_hash": sha256_text(
                    f"int {name}() {{ return {index}; }}\n"
                ),
                "source_pair_id": "fixture/java/Clone0",
                "source_method_index": index,
            }
            for index, name in enumerate(names)
        ],
        "transformation": {"kind": "good_name"},
        "provenance": {"fixture": True},
    }]
    write_jsonl(records_path, records)
    write_jsonl(errors_path, [])
    write_jsonl(method_names_path, rows)
    StepManifest.create(
        step="dataset_variant_good_name",
        configuration={"condition": "good_name"},
        inputs={},
        outputs={
            "records.jsonl": records_path.read_text(encoding="utf-8"),
            "errors.jsonl": errors_path.read_text(encoding="utf-8"),
            "method_names/java.jsonl": method_names_path.read_text(encoding="utf-8"),
        },
        counts={"success": 1, "skip": 0, "error": 0},
        strategies={},
    ).write(directory / "manifest.json")


def config(input_dir: Path, output_dir: Path) -> NameEmbeddingConfig:
    return NameEmbeddingConfig(
        dataset="fixture",
        language="java",
        embedding_model="embedding-model",
        good_name_dir=input_dir,
        output_dir=output_dir,
        batch_size=1,
    )


class EmbeddingBatchPrepareTest(unittest.TestCase):
    def test_prepare_writes_deterministic_embedding_requests_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "good-name"
            work_dir = root / "work"
            write_good_name_artifact(input_dir, ("writeValue", "readValue"))

            prepared = prepare_embedding_batch(
                config(input_dir, root / "name-pool"),
                work_dir,
                request_size=1,
            )

            requests = [
                json.loads(line)
                for line in (work_dir / "input.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(requests, [
                {
                    "custom_id": "embedding-request-000000",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "embedding-model",
                        "input": ["readValue"],
                    },
                },
                {
                    "custom_id": "embedding-request-000001",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "embedding-model",
                        "input": ["writeValue"],
                    },
                },
            ])
            manifest = [
                json.loads(line)
                for line in (work_dir / "manifest.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(
                [(row["custom_id"], row["request_index"], row["names"])
                 for row in manifest],
                [
                    ("embedding-request-000000", 0, ["readValue"]),
                    ("embedding-request-000001", 1, ["writeValue"]),
                ],
            )
            self.assertEqual(prepared.request_count, 2)
            self.assertEqual(prepared.unique_name_count, 2)
            validated = validate_prepared_embedding_batch(
                work_dir, config(input_dir, root / "name-pool")
            )
            self.assertEqual(validated.prepared_hash, prepared.prepared_hash)

    def test_prepare_is_idempotent_after_submission_for_same_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "good-name"
            work_dir = root / "work"
            output_dir = root / "name-pool"
            write_good_name_artifact(input_dir, ("writeValue", "readValue"))
            first = prepare_embedding_batch(
                config(input_dir, output_dir), work_dir, request_size=1
            )
            (work_dir / "batch.json").write_text(
                '{"id":"batch_1"}\n', encoding="utf-8"
            )

            second = prepare_embedding_batch(
                config(input_dir, output_dir), work_dir, request_size=1
            )

            self.assertEqual(second.prepared_hash, first.prepared_hash)
            self.assertEqual(
                (work_dir / "batch.json").read_text(encoding="utf-8"),
                '{"id":"batch_1"}\n',
            )

    def test_prepare_refuses_changed_identity_after_submission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_input = root / "good-name-first"
            second_input = root / "good-name-second"
            work_dir = root / "work"
            output_dir = root / "name-pool"
            write_good_name_artifact(first_input, ("writeValue", "readValue"))
            write_good_name_artifact(second_input, ("writeValue", "parseValue"))
            prepare_embedding_batch(
                config(first_input, output_dir), work_dir, request_size=1
            )
            (work_dir / "batch.json").write_text(
                '{"id":"batch_1"}\n', encoding="utf-8"
            )
            before = {
                path.name: path.read_bytes()
                for path in work_dir.iterdir()
            }

            with self.assertRaisesRegex(
                NameEmbeddingProtocolError, "submitted Batch state"
            ):
                prepare_embedding_batch(
                    config(second_input, output_dir), work_dir, request_size=1
                )

            self.assertEqual(
                {path.name: path.read_bytes() for path in work_dir.iterdir()},
                before,
            )


class FakeFiles:
    def __init__(self) -> None:
        self.created: list[dict[str, object]] = []
        self.contents: dict[str, bytes] = {}

    def create(self, **kwargs: object) -> object:
        self.created.append(kwargs)
        return SimpleNamespace(id="file_input_1")

    def content(self, file_id: str) -> object:
        return SimpleNamespace(content=self.contents[file_id])


class FakeBatches:
    def __init__(self) -> None:
        self.created: list[dict[str, object]] = []
        self.retrieved: list[str] = []
        self.remote = SimpleNamespace(
            id="batch_1",
            status="validating",
            endpoint="/v1/embeddings",
            input_file_id="file_input_1",
            output_file_id=None,
            error_file_id=None,
        )

    def create(self, **kwargs: object) -> object:
        self.created.append(kwargs)
        return self.remote

    def retrieve(self, batch_id: str) -> object:
        self.retrieved.append(batch_id)
        return self.remote


class FakeOpenAI:
    def __init__(self) -> None:
        self.files = FakeFiles()
        self.batches = FakeBatches()


class EmbeddingBatchLifecycleTest(unittest.TestCase):
    def prepared_work(self, root: Path) -> Path:
        input_dir = root / "good-name"
        work_dir = root / "work"
        write_good_name_artifact(input_dir, ("writeValue", "readValue"))
        prepare_embedding_batch(
            config(input_dir, root / "name-pool"), work_dir, request_size=1
        )
        return work_dir

    def test_submit_creates_only_embeddings_batch_and_refuses_resubmission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = self.prepared_work(Path(temporary))
            fake = FakeOpenAI()

            result = embedding_batch_cli.main(
                ["submit", "--work-dir", str(work_dir)], client=fake
            )

            self.assertEqual(result, 0)
            self.assertEqual(len(fake.files.created), 1)
            self.assertEqual(fake.files.created[0]["purpose"], "batch")
            self.assertEqual(fake.batches.created, [{
                "input_file_id": "file_input_1",
                "endpoint": "/v1/embeddings",
                "completion_window": "24h",
            }])
            state = json.loads(
                (work_dir / "batch.json").read_text(encoding="utf-8")
            )
            self.assertEqual(state["id"], "batch_1")
            self.assertEqual(state["endpoint"], "/v1/embeddings")
            with self.assertRaisesRegex(ValueError, "already exists"):
                embedding_batch_cli.main(
                    ["submit", "--work-dir", str(work_dir)], client=fake
                )
            self.assertEqual(len(fake.files.created), 1)
            self.assertEqual(len(fake.batches.created), 1)

    def test_status_retrieves_only_saved_embedding_batch_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = self.prepared_work(Path(temporary))
            fake = FakeOpenAI()
            embedding_batch_cli.main(
                ["submit", "--work-dir", str(work_dir)], client=fake
            )

            result = embedding_batch_cli.main(
                ["status", "--work-dir", str(work_dir)], client=fake
            )

            self.assertEqual(result, 0)
            self.assertEqual(fake.batches.retrieved, ["batch_1"])

    def test_download_writes_only_files_from_saved_batch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = self.prepared_work(Path(temporary))
            fake = FakeOpenAI()
            embedding_batch_cli.main(
                ["submit", "--work-dir", str(work_dir)], client=fake
            )
            fake.batches.remote = SimpleNamespace(
                id="batch_1",
                status="completed",
                endpoint="/v1/embeddings",
                input_file_id="file_input_1",
                output_file_id="file_output_1",
                error_file_id="file_error_1",
            )
            fake.files.contents = {
                "file_output_1": b'{"custom_id":"embedding-request-000000"}\n',
                "file_error_1": b'{"custom_id":"embedding-request-000001"}\n',
            }

            result = embedding_batch_cli.main(
                ["download", "--work-dir", str(work_dir)], client=fake
            )

            self.assertEqual(result, 0)
            self.assertEqual(fake.batches.retrieved, ["batch_1"])
            self.assertEqual(
                (work_dir / "output.jsonl").read_bytes(),
                fake.files.contents["file_output_1"],
            )
            self.assertEqual(
                (work_dir / "error.jsonl").read_bytes(),
                fake.files.contents["file_error_1"],
            )
            state = json.loads(
                (work_dir / "batch.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                state["downloaded_artifacts"]["output.jsonl"]["file_id"],
                "file_output_1",
            )

    def test_status_rejects_remote_endpoint_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = self.prepared_work(Path(temporary))
            fake = FakeOpenAI()
            embedding_batch_cli.main(
                ["submit", "--work-dir", str(work_dir)], client=fake
            )
            fake.batches.remote.endpoint = "/v1/responses"

            with self.assertRaisesRegex(ValueError, "endpoint"):
                embedding_batch_cli.main(
                    ["status", "--work-dir", str(work_dir)], client=fake
                )


class EmbeddingBatchMergeTest(unittest.TestCase):
    def downloaded_work(
        self,
        root: Path,
        output_rows: list[dict[str, object]],
        error_rows: list[dict[str, object]] | None = None,
    ) -> tuple[Path, NameEmbeddingConfig]:
        input_dir = root / "good-name"
        work_dir = root / "work"
        embedding_config = config(input_dir, root / "name-pool")
        write_good_name_artifact(input_dir, ("writeValue", "readValue"))
        prepare_embedding_batch(embedding_config, work_dir, request_size=2)
        fake = FakeOpenAI()
        embedding_batch_cli.main(
            ["submit", "--work-dir", str(work_dir)], client=fake
        )
        fake.batches.remote = SimpleNamespace(
            id="batch_1",
            status="completed",
            endpoint="/v1/embeddings",
            input_file_id="file_input_1",
            output_file_id="file_output_1",
            error_file_id="file_error_1" if error_rows else None,
        )
        fake.files.contents = {
            "file_output_1": (
                "".join(json.dumps(row) + "\n" for row in output_rows).encode()
            ),
        }
        if error_rows:
            fake.files.contents["file_error_1"] = (
                "".join(json.dumps(row) + "\n" for row in error_rows).encode()
            )
        embedding_batch_cli.main(
            ["download", "--work-dir", str(work_dir)], client=fake
        )
        return work_dir, embedding_config

    def test_merge_validates_response_indexes_and_writes_complete_name_pool(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work_dir, embedding_config = self.downloaded_work(root, [{
                "id": "batch_req_1",
                "custom_id": "embedding-request-000000",
                "response": {
                    "status_code": 200,
                    "request_id": "req_1",
                    "body": {
                        "model": "embedding-model",
                        "data": [
                            {"index": 1, "embedding": [3.0, 4.0]},
                            {"index": 0, "embedding": [4.0, 3.0]},
                        ],
                        "usage": {"prompt_tokens": 2, "total_tokens": 2},
                    },
                },
                "error": None,
            }])

            result = merge_embedding_batch(embedding_config, work_dir)

            self.assertEqual((result.success_count, result.error_count), (2, 0))
            complete = read_complete_name_pool_input(
                embedding_config.output_dir,
                "fixture",
                "java",
                "embedding-model",
            )
            self.assertEqual(complete.embeddings["readValue"].vector, [4.0, 3.0])
            self.assertEqual(complete.embeddings["writeValue"].vector, [3.0, 4.0])
            manifest = json.loads(
                (embedding_config.output_dir / "manifest.json").read_text()
            )
            self.assertEqual(manifest["configuration"]["execution_mode"], "openai_batch")
            self.assertEqual(manifest["configuration"]["batch_id"], "batch_1")

    def test_merge_records_provider_error_for_each_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            provider_error = {
                "id": "batch_req_1",
                "custom_id": "embedding-request-000000",
                "response": None,
                "error": {"code": "invalid_request", "message": "bad input"},
            }
            work_dir, embedding_config = self.downloaded_work(
                root, [], [provider_error]
            )

            result = merge_embedding_batch(embedding_config, work_dir)

            self.assertEqual((result.success_count, result.error_count), (0, 2))
            errors = [json.loads(line) for line in
                      (embedding_config.output_dir / "errors.jsonl").read_text().splitlines()]
            self.assertEqual({row["name"] for row in errors}, {"readValue", "writeValue"})
            self.assertTrue(all(row["custom_id"] == "embedding-request-000000" for row in errors))
            manifest = json.loads(
                (embedding_config.output_dir / "manifest.json").read_text()
            )
            self.assertEqual(manifest["status"], "failed")

    def test_merge_records_duplicate_response_as_explicit_name_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {
                "id": "batch_req_1",
                "custom_id": "embedding-request-000000",
                "response": None,
                "error": {"code": "invalid_request", "message": "bad input"},
            }
            duplicate = {**row, "id": "batch_req_2"}
            work_dir, embedding_config = self.downloaded_work(root, [row, duplicate])

            result = merge_embedding_batch(embedding_config, work_dir)

            self.assertEqual((result.success_count, result.error_count), (0, 2))
            errors = [json.loads(line) for line in
                      (embedding_config.output_dir / "errors.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["error_category"] == "duplicate_batch_response" for row in errors))


if __name__ == "__main__":
    unittest.main()
