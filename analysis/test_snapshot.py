"""Small contract checks for the released prediction matrix."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inputs import CROSS, TRANSFER, decode, load
from reporting import comparison, manuscript_rows
from reproduce import ROOT
from transitions import SAMPLES, pooled_result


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


class ReportingTests(unittest.TestCase):
    def record(self, observed, draw):
        counts = np.tile(np.array(draw), (SAMPLES + 1, 1, 1))
        counts[0] = observed
        identity = dict(gold="Clone", scope="overall", level="all", transition="improvement")
        row, _ = pooled_result(counts, identity, SAMPLES)
        return comparison(row, counts)

    def test_homogeneous_group_is_descriptive(self):
        row = self.record([[12, 0], [35, 11]], [[12, 0], [35, 12]])
        self.assertEqual(row["status"], "withheld")
        self.assertEqual(row["incorrect_rate"], 0)
        self.assertEqual(row["correct_rate"], 11 / 35)
        for key in ("raw_p", "holm_p", "ci_low", "ci_high", "holm_upper", "significant"):
            self.assertIsNone(row[key])

    def test_empty_draw_is_unavailable(self):
        row = self.record([[12, 1], [35, 11]], [[0, 0], [47, 12]])
        self.assertEqual(row["reason"], "empty_group_in_bootstrap_draw")
        self.assertEqual(row["invalid_draws"], SAMPLES)
        self.assertIsNone(row["raw_p"])

    def test_zero_tail_uses_exact_upper_endpoint(self):
        counts = [[100, 5], [100, 20]]
        row = self.record(counts, counts)
        self.assertEqual(row["tail_count"], 0)
        self.assertAlmostEqual(row["mc_high"], 1 - (0.01 / 72) ** (1 / SAMPLES), places=12)

    def test_missing_family_members_fail(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            manuscript_rows([], {})


if __name__ == "__main__":
    unittest.main()
