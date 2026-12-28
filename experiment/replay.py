"""Apply archived naming decisions to rebuilt methods. Never contact a provider."""
import argparse
import hashlib
import json
from pathlib import Path

from lib.data import read_jsonl, write_jsonl
from rename.good_name.run import GoodNameRunConfig, run_good_name_variant
from rename.semantic_mismatch_name.variant_run import SemanticMismatchApplyConfig, run_semantic_mismatch_apply
from prompts.run import CLONE_DETECTION_CONDITIONS
from additional_experiments.core import EXPERIMENTS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiment/output"
ARCHIVE = ROOT / "data/assignments"
GROUPS = ("femp/java", "scb/c", "scb/cs", "scb/java", "scb/py")
EMBEDDING = "text-embedding-3-large"


def prompt_paths(group):
    yield f"method_naming/{group}/mask"
    for condition in CLONE_DETECTION_CONDITIONS:
        yield f"clone_detection/{group}/{condition}"
    for condition in EXPERIMENTS:
        yield f"additional/{condition}/{group}"


def requests(root, relative):
    folder = root / "prompts" / relative
    if (folder / "errors.jsonl").read_bytes():
        raise ValueError(f"prompt errors in {folder}")
    rows = {}
    for prompt in read_jsonl(folder / "prompts.jsonl"):
        key = prompt["metadata"]["id"]
        if key in rows:
            raise ValueError(f"duplicate {relative}: {key}")
        rows[key] = [prompt["input"], prompt["metadata"]]
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_requests(root, naming):
    frozen = json.loads((ARCHIVE / "requests.json").read_text())
    total = 0
    for group in GROUPS:
        for path in prompt_paths(group):
            if path.startswith("method_naming/") != naming:
                continue
            rows = requests(root, path)
            if digest(rows) != frozen[path]:
                raise ValueError(f"messages or metadata differ from the study: {path}")
            total += len(rows)
    if total != (10300 if naming else 61800):
        raise ValueError(f"unexpected prompt count: {total}")
    print(f"Verified {total} sets of messages and metadata.")


def replay(group):
    dataset, language = group.split("/")
    frozen = ARCHIVE / group
    variants = OUTPUT / "dataset_variants"
    selection = frozen / "semantic_mismatch_selection"
    names = {r["method_id"]: r["good_name"] for r in read_jsonl(
        selection / "semantic_mismatch_names" / f"{language}.jsonl")}
    prompts = requests(OUTPUT, f"method_naming/{group}/mask")
    if names.keys() != prompts.keys():
        raise ValueError(f"method identity mismatch: {group}")
    config = json.loads((frozen / "naming.json").read_text())
    projections = []
    for key, (messages, metadata) in prompts.items():
        settings = config["overrides"].get(key, config["default"])
        projections.append({
            "text": names[key], "prompt": {"messages": messages},
            "model_name": config["model_name"], "model_path": config["model_path"],
            "generation_config": settings["generation_config"],
            "metadata": {"dataset_metadata": metadata, "archive_projection": True,
                         **settings["metadata"]},
        })
    dest = ROOT / "build/naming_projection" / group / "names.jsonl"
    dest.parent.mkdir(parents=True)
    write_jsonl(dest, projections)
    aligned = run_good_name_variant(GoodNameRunConfig(
        dataset, language, variants / "mask", dest, variants / "good_name" / group))
    if aligned.error_count or aligned.success_count != len(names):
        raise ValueError(f"aligned variant failed: {group}: {aligned}")
    mismatch = run_semantic_mismatch_apply(SemanticMismatchApplyConfig(
        dataset, language, EMBEDDING, variants / "mask", selection,
        variants / "semantic_mismatch_name" / group))
    if mismatch.error_count or mismatch.success_count != len(names):
        raise ValueError(f"mismatch variant failed: {group}: {mismatch}")
    print(f"{group}: {aligned.success_count} pairs per condition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["apply", "verify"])
    args = parser.parse_args()
    check_requests(OUTPUT, naming=True)
    if args.stage == "apply":
        for group in GROUPS:
            replay(group)
    else:
        check_requests(OUTPUT, naming=False)
