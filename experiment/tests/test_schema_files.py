from __future__ import annotations

import json
from pathlib import Path
import unittest


class SchemaFilesTest(unittest.TestCase):
    def test_all_public_json_schemas_are_versioned(self) -> None:
        schema_root = Path(__file__).resolve().parents[1] / "schemas"
        schemas = sorted(schema_root.glob("*-v1.json"))
        self.assertEqual(
            [path.name for path in schemas],
            [
                "method-pair-record-v1.json",
                "prompt-record-v1.json",
                "step-manifest-v1.json",
            ],
        )
        self.assertTrue(all(json.loads(path.read_text())["$id"] == path.name for path in schemas))


if __name__ == "__main__":
    unittest.main()
