"""Small contract checks for the released prediction matrix."""
import csv
import tempfile
import unittest
from pathlib import Path

from inputs import CROSS, TRANSFER, decode, load
from reproduce import ROOT


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "predictions/decisions.csv").open(newline="") as source:
            reader = csv.DictReader(source)
            cls.row = next(r for r in reader if r["expected"] == "True")

    def test_missing_decision(self):
        with self.assertRaisesRegex(ValueError, "invalid mask"):
            decode(dict(self.row, mask=""))

    def test_duplicate_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.row))
                writer.writeheader()
                writer.writerows([self.row, self.row])
            with self.assertRaisesRegex(ValueError, "duplicate model-pair"):
                load(path)

    def test_control_scope(self):
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            decode({**self.row, TRANSFER: "False"})
        with self.assertRaisesRegex(ValueError, "invalid " + CROSS):
            decode({**self.row, CROSS: ""})

    def test_nonfinite_similarity(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            decode(dict(self.row, tsed="nan"))

    def test_saved_precision(self):
        value = "1.0000000000000002"
        row = dict(self.row, original_cosine=value)
        decode(row)
        self.assertEqual(row["original_cosine"], float(value))

    def test_gold_and_identity(self):
        with self.assertRaisesRegex(ValueError, "gold label"):
            decode(dict(self.row, expected="False"))


if __name__ == "__main__":
    unittest.main()
