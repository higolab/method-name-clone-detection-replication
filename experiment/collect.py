"""Join complete inferences to the study population. Reject missing or unexpected units."""
import argparse
import csv
import json
from pathlib import Path

from replay import (ARCHIVE, CLONE_DETECTION_CONDITIONS, EXPERIMENTS, GROUPS, OUTPUT, ROOT,
                    digest, read_jsonl, requests)

MODELS = {"gemma4": "gemma4", "qwen3_6": "qwen3_6", "gpt-5.6-sol": "gpt-5_6_sol"}
CONFIG = {"max_new_tokens": 16, "temperature": 0.0, "top_p": 1.0, "top_k": 1}
CROSS = "pair_level_shuffled_good_name"
TRANSFER = "similar_but_wrong_name"
STEM = "type4_clone_definition_prompt"


def decisions(folder, model, prompts):
    errors = folder / f"{STEM}.errors.jsonl"
    if errors.read_bytes():
        raise ValueError(f"unresolved errors in {errors}")
    pending = prompts.copy()
    for row in read_jsonl(folder / f"{STEM}.jsonl"):
        md = row["metadata"]["dataset_metadata"]
        key = md["id"]
        if key not in pending:
            raise ValueError(f"{folder}: unexpected or duplicate pair {key}")
        if row["model_name"] != model or row["generation_config"] != CONFIG:
            raise ValueError(f"{folder}: wrong model or generation configuration for {key}")
        if [row["prompt"]["messages"], md] != pending.pop(key):
            raise ValueError(f"{folder}: request mismatch for {key}")
        label = row["text"].strip()
        if label not in ("Yes", "No"):
            raise ValueError(f"{folder}: invalid answer for {key}: {label!r}")
        yield key, str(label == "Yes")
    if pending:
        raise ValueError(f"{folder}: missing {len(pending)} pairs: {sorted(pending)}")


def populate(output, prompts_root, rows, fresh):
    frozen = json.loads((ARCHIVE / "requests.json").read_text())
    count = 0
    for group in GROUPS:
        for condition in (*CLONE_DETECTION_CONDITIONS, *EXPERIMENTS):
            main = condition in CLONE_DETECTION_CONDITIONS
            path = f"clone_detection/{group}/{condition}" if main else f"additional/{condition}/{group}"
            prompts = requests(prompts_root, path)
            if (not fresh or condition in ("original", "mask")) and digest(prompts) != frozen[path]:
                raise ValueError(f"cannot reuse measurements with different inputs: {path}")
            for model, adapter in MODELS.items():
                folder = (output / "inference" / adapter / group / condition if main else
                          output / "additional/inference" / adapter / condition / group)
                for pair, value in decisions(folder, model, prompts):
                    row = rows[model, pair]
                    md = prompts[pair][1]
                    gold = "Clone" if row["expected"] == "True" else "NonClone"
                    if (md["pair_id"], md["condition"], md["expected_label"], md["dataset"], md["language"]) != (
                            pair, condition, gold, row["dataset"], row["language"]):
                        raise ValueError(f"{folder}: invalid label or key for {pair}")
                    if row[condition] is not None:
                        raise ValueError(f"{folder}: out-of-scope or duplicate decision for {pair}")
                    row[condition] = value
                    count += 1
    if count != 185400 or any(None in r.values() for r in rows.values()):
        raise ValueError(f"incomplete collection: {count} decisions")
    print(f"Validated {count} decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-root", type=Path, default=OUTPUT)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--fresh-features", type=Path, help="New name similarities and donor assignments")
    parser.add_argument("--verify-snapshot", action="store_true")
    args = parser.parse_args()
    reference = ROOT / "predictions/decisions.csv"
    rows = {}
    with reference.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        for row in reader:
            key = row["model"], row["pair_id"]
            if key in rows:
                raise ValueError(f"duplicate reference row: {key}")
            for condition in (*CLONE_DETECTION_CONDITIONS, *EXPERIMENTS):
                excluded = TRANSFER if row["expected"] == "True" else CROSS
                row[condition] = "" if condition == excluded else None
            rows[key] = row
    if len(rows) != 30900:
        raise ValueError(f"unexpected population: {len(rows)}")
    populate(args.inference_root, OUTPUT, rows, args.fresh_features is not None)
    if args.fresh_features:
        from features import apply_features
        apply_features(rows, args.fresh_features)
    with args.destination.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    if args.verify_snapshot:
        if args.destination.read_bytes() != reference.read_bytes():
            raise ValueError("decisions or measurements differ from the archived CSV")
        print("All decisions match the archived CSV byte for byte.")


if __name__ == "__main__":
    main()
