import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect import CONFIG, STEM, decisions
from features import original_vectors
from replay import EMBEDDING, digest, requests


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.md = {"id": "fixture/java/Clone0"}
        self.messages = [{"role": "user", "content": "mock"}]
        self.inputs = {self.md["id"]: [self.messages, self.md]}
        self.response = {"text": "Yes", "model_name": "fixture", "model_path": "fixture",
                         "generation_config": CONFIG, "prompt": {"messages": self.messages},
                         "metadata": {"dataset_metadata": self.md}}
        self.errors = self.root / (STEM + ".errors.jsonl")
        self.errors.touch()

    def extract(self, rows):
        (self.root / (STEM + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return list(decisions(self.root, "fixture", self.inputs))

    def test_valid_response(self):
        self.assertEqual(self.extract([self.response]), [(self.md["id"], "True")])

    def test_wrong_or_missing_response(self):
        for rows in ([], [self.response, self.response], [dict(self.response, text="Perhaps")],
                     [dict(self.response, model_name="other")],
                     [dict(self.response, prompt={"messages": []})]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.extract(rows)

    def test_unresolved_failure(self):
        self.errors.write_text('{"operation":"inference"}\n')
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.extract([self.response])

    def test_digest_binds_messages_and_metadata(self):
        directory = self.root / "prompts/fixture"
        directory.mkdir(parents=True)
        (directory / "errors.jsonl").touch()
        row = {"input": self.messages, "metadata": self.md}
        file = directory / "prompts.jsonl"
        file.write_text(json.dumps(row) + "\n")
        self.assertEqual(digest(requests(self.root, "fixture")), digest(self.inputs))
        self.assertNotEqual(digest(self.inputs), digest({self.md["id"]: [[], self.md]}))
        file.write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            requests(self.root, "fixture")

    def test_original_embedding_indices(self):
        names = ["first", "second"]
        request = {"custom_id": "mock", "body": {"input": names, "model": EMBEDDING}}
        (self.root / "input.jsonl").write_text(json.dumps(request) + "\n")
        data = [{"index": i, "embedding": [float(i + 1)] * 3072} for i in (1, 0)]
        response = {"custom_id": "mock", "error": None,
                    "response": {"status_code": 200, "body": {"model": EMBEDDING, "data": data}}}
        output = self.root / "output.jsonl"
        output.write_text(json.dumps(response) + "\n")
        vectors = original_vectors(self.root, names)
        self.assertEqual(vectors["second"].vector[0], 2.)
        data[1]["index"] = 1
        output.write_text(json.dumps(response) + "\n")
        with self.assertRaisesRegex(ValueError, "index"):
            original_vectors(self.root, names)
