from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


QUERY = """
SELECT
    V.pairid AS pairid,
    V.consensus AS consensus,
    P.leftMethodID AS left_method_id,
    P.rightMethodID AS right_method_id,
    L.name AS left_name,
    R.name AS right_name,
    L.path AS left_path,
    R.path AS right_path,
    L.start AS left_start,
    L.end AS left_end,
    R.start AS right_start,
    R.end AS right_end,
    L.repo AS left_repo,
    R.repo AS right_repo,
    L.revision AS left_revision,
    R.revision AS right_revision,
    L.rtext AS left_rtext,
    R.rtext AS right_rtext
FROM verifiedpairs V
JOIN pairs P ON P.id = V.pairid
JOIN methods L ON L.id = P.leftMethodID
JOIN methods R ON R.id = P.rightMethodID
WHERE V.consensus IN (0, 1)
ORDER BY V.pairid ASC
"""


def main(directory: Path) -> int:
    db_path = directory / "ijadataset.db"
    output_dir = directory / "Java"
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    output_dir.mkdir(parents=True, exist_ok=False)

    counters = {"Clone": 0, "NonClone": 0}
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(QUERY):
            label = "Clone" if row["consensus"] == 1 else "NonClone"
            index = counters[label]
            counters[label] += 1

            class_name = f"{label}{index}"
            output_path = output_dir / f"{class_name}.java"
            output_path.write_text(render_java_file(class_name, label, row), encoding="utf-8", newline="\n")

    print(f"generated Clone files: {counters['Clone']}")
    print(f"generated NonClone files: {counters['NonClone']}")
    print(f"output directory: {output_dir}")
    return 0


def render_java_file(class_name: str, label: str, row: sqlite3.Row) -> str:
    metadata = {
        "dataset": "femp",
        "pairid": row["pairid"],
        "consensus": row["consensus"],
        "label": label,
        "leftMethodID": row["left_method_id"],
        "rightMethodID": row["right_method_id"],
        "leftName": row["left_name"],
        "rightName": row["right_name"],
        "leftPath": row["left_path"],
        "rightPath": row["right_path"],
        "leftStart": row["left_start"],
        "leftEnd": row["left_end"],
        "rightStart": row["right_start"],
        "rightEnd": row["right_end"],
        "leftRepo": row["left_repo"],
        "rightRepo": row["right_repo"],
        "leftRevision": row["left_revision"],
        "rightRevision": row["right_revision"],
    }

    left_method = decode_text(row["left_rtext"])
    right_method = decode_text(row["right_rtext"])
    metadata_json = json.dumps(metadata, ensure_ascii=False, indent=2)
    return f"public class {class_name} {{\n/*\n{metadata_json}\n*/\n\n{left_method}\n\n{right_method}\n\n}}\n"


def decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
