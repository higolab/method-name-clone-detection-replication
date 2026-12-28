"""Regression checks for the study's Aligned-only cosine conversion."""
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features


class MeasurementTest(unittest.TestCase):
    def test_raw_and_analysis_values_for_target_and_donor(self):
        unit = [1., 1., 1.]
        above = features.cosine(unit, unit)
        below = features.cosine(unit, [-1., -1., -1.])
        self.assertGreater(above, 1.)
        self.assertLess(below, -1.)
        group = "fixture/java"
        first, second, negative = [f"{group}/{p}" for p in ("Clone0", "Clone1", "NonClone0")]
        aligned = [(first, above, second), (second, below, first), (negative, 0.125, "")]
        originals = {first: above, second: below, negative: 0.75}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tsed").mkdir()
            (root / "tsed/errors.jsonl").touch()
            (root / "tsed/pair_features.csv").write_text(
                "pair_id,tsed\n" + "".join(f"{key},0.5\n" for key in originals))
            with (patch.object(features, "GROUPS", [group]),
                  patch.object(features, "requests", return_value={}),
                  patch.object(features, "original_cosines", return_value=originals.copy()),
                  patch.object(features, "aligned_cosines", return_value=aligned)):
                features.measure(root)
            rows = json.loads((root / "features.json").read_text())["pairs"]
            self.assertEqual(rows[first]["cosine"], 1.)
            self.assertEqual(rows[second]["cosine"], -1.)
            self.assertEqual(rows[first]["assigned_cosine"], -1.)
            self.assertEqual(rows[second]["assigned_cosine"], 1.)
            self.assertEqual(rows[negative]["cosine"], 0.125)
            self.assertEqual(rows[negative]["assigned_cosine"], "")
            self.assertEqual({k: row["original_cosine"] for k, row in rows.items()}, originals)
            with (root / "measurements.csv").open() as stream:
                raw = {r["pair_id"]: float(r["aligned_raw"]) for r in csv.DictReader(stream)}
            self.assertEqual(raw, {first: above, second: below, negative: 0.125})

    def test_all_archived_pairs(self):
        path = Path(__file__).resolve().parents[2] / "data/measurements.csv"
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10300)
        pairs = {r["pair_id"]: dict(tsed=r["tsed"], aligned_raw=float(r["aligned_raw"]),
                                    donor_pair_id="") for r in rows}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "measurements.csv"
            features.import_measurements(output, pairs)
            with output.open() as stream:
                self.assertEqual(list(csv.DictReader(stream)), rows)
        decisions = path.parents[1] / "predictions/decisions.csv"
        with decisions.open() as stream:
            for record in csv.DictReader(stream):
                pair = record["pair_id"]
                self.assertEqual(pairs[pair]["cosine"], float(record["cosine"]), pair)
                self.assertEqual(pairs[pair]["tsed"], float(record["tsed"]), pair)
                if record["donor_pair_id"]:
                    donor = pairs[record["donor_pair_id"]]
                    self.assertEqual(donor["cosine"], float(record["assigned_cosine"]), pair)

    def test_nonfinite_measurements_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                features.aligned_study_value(value)
