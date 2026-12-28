"""Check pre-import measurements, donor joins and the analysis's CSV conversion."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify(tsed_path):
    measurements = ROOT / "data/measurements.csv"
    raw = pd.read_csv(measurements, float_precision="round_trip").set_index("pair_id")
    if not raw.index.is_unique:
        raise ValueError("duplicate archived measurement")
    changed = raw.loc[raw.aligned_raw != raw.aligned_archived]
    if len(changed) != 362 or not (changed.aligned_raw.eq(1.0000000000000002)
                                   & changed.aligned_archived.eq(1.)).all():
        raise ValueError("unexpected historical cosine conversion")
    if tsed_path:
        rebuilt = pd.read_csv(tsed_path, float_precision="round_trip").set_index("pair_id")
        pd.testing.assert_series_equal(rebuilt.tsed.sort_index(), raw.tsed.sort_index(), check_exact=True)
    imported = pd.read_csv(measurements).set_index("pair_id")
    table = pd.read_csv(ROOT / "predictions/decisions.csv", float_precision="round_trip")
    if len(raw) != 10300 or len(table) != 30900 or set(table.pair_id) != set(raw.index):
        raise ValueError("measurement population mismatch")
    for feature, field in (("aligned_archived", "cosine"), ("tsed", "tsed")):
        if not table.pair_id.map(imported[feature]).eq(table[field]).all():
            raise ValueError(f"archived import mismatch for {feature}")
    positives = table.loc[table.expected]
    if not positives.donor_pair_id.map(imported.aligned_archived).eq(positives.assigned_cosine).all():
        raise ValueError("donor measurement mismatch")
    print("Verified 10,300 measurement pairs and their imported values across three models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsed", type=Path)
    verify(parser.parse_args().tsed)
