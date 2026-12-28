from __future__ import annotations

import argparse
import json
from pathlib import Path

from .batch import download, model, prepare_requests, status, submit
from .records import build_original_name_pool, load_original_name_pairs


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--records", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, default=Path("build/original_names"))
    for name in ("submit", "status", "download"):
        item = sub.add_parser(name); item.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        pairs, errors = load_original_name_pairs(args.records)
        root = args.output_dir
        root.mkdir(parents=True, exist_ok=False)
        names = [row["name"] for row in build_original_name_pool(pairs)]
        prepare_requests(names, root / "batch")
        (root / "pairs.jsonl").write_text("".join(json.dumps(pair.__dict__, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8")
        (root / "errors.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in errors), encoding="utf-8")
        (root / "manifest.json").write_text(json.dumps({"stage": "original_name_embedding_batch", "model": model(), "pair_count": len(pairs), "unique_name_count": len(names), "error_count": len(errors), "execution": "prepared_only"}, indent=2) + "\n", encoding="utf-8")
        return 1 if errors else 0
    work = args.output_dir / "batch"
    if args.command == "submit": submit(work)
    elif args.command == "status": print(json.dumps(status(work), indent=2))
    else: download(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
