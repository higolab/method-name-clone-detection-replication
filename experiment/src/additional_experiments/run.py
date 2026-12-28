from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from lib.artifacts import AtomicDirectory, StepManifest, sha256_text
from lib.code import CodeOperationError
from lib.data import read_complete_variant_records, write_jsonl

from .core import (
    DEFAULT_SEED,
    EXPERIMENTS,
    NAME_ONLY,
    PAIR_LEVEL_SHUFFLED_GOOD_NAME,
    SIMILAR_BUT_WRONG_NAME,
    assign_clone_donors,
    assign_sattolo_donors,
    build_name_only_prompt,
    build_renamed_prompt,
    index_good_name_mapping,
    rename_target_with_donor,
)


@dataclass(frozen=True)
class RunConfig:
    experiment: str
    dataset: str
    language: str
    good_name_dir: Path
    output_dir: Path
    seed: int = DEFAULT_SEED
    replace: bool = False


def run(config: RunConfig) -> tuple[int, int]:
    if config.experiment not in EXPERIMENTS:
        raise ValueError(f"unsupported additional experiment: {config.experiment}")
    variant = read_complete_variant_records(
        config.good_name_dir, config.dataset, config.language, "good_name"
    )
    mapping_path = config.good_name_dir / "mappings" / f"{config.language}.jsonl"
    mapping_text = mapping_path.read_text(encoding="utf-8")
    manifest = json.loads(variant.inputs["variant/manifest.json"])
    mapping_key = f"mappings/{config.language}.jsonl"
    mapping_hash = sha256_text(mapping_text)
    if manifest.get("outputs", {}).get(mapping_key) != mapping_hash:
        raise ValueError("Good-name mapping hash does not match complete variant manifest")
    mapping_rows = _read_mapping_rows(mapping_text)
    names = index_good_name_mapping(variant.records, mapping_rows)
    targets, donor_ids = _select(config, variant.records)
    prompts: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for target, donor_id in zip(targets, donor_ids, strict=True):
        pair_id = str(target["pair_id"])
        donor = names[donor_id]
        assignment = {
            "target_pair_id": pair_id,
            "donor_pair_id": None if config.experiment == NAME_ONLY else donor_id,
            "target_original_names": [method["name"] for method in target["methods"]],
            "applied_good_names": [donor.left, donor.right],
            "seed": config.seed,
            "experiment": config.experiment,
        }
        try:
            if config.experiment == NAME_ONLY:
                prompt = build_name_only_prompt(
                    target, donor, variant.manifest_hash, mapping_hash
                )
            else:
                renamed = rename_target_with_donor(target, donor)
                prompt = build_renamed_prompt(
                    renamed,
                    target=target,
                    donor=donor,
                    experiment=config.experiment,
                    seed=config.seed,
                    manifest_hash=variant.manifest_hash,
                    mapping_hash=mapping_hash,
                )
            prompts.append(prompt.to_dict())
            assignments.append({**assignment, "validation": "passed"})
        except (CodeOperationError, ValueError) as exc:
            errors.append({
                **assignment,
                "operation": "rename_method" if config.experiment != NAME_ONLY else "build_name_only_prompt",
                "error_category": getattr(exc, "error_category", type(exc).__name__),
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "validation": "failed",
                "dataset": config.dataset,
                "language": config.language,
            })
    _write(config, variant.inputs | {mapping_key: mapping_text}, prompts, errors, assignments,
           variant.manifest_hash, mapping_hash, len(targets))
    return len(prompts), len(errors)


def _select(config: RunConfig, records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    ordered = sorted(records, key=lambda item: str(item["pair_id"]))
    clones = [item for item in ordered if item["expected_label"] == "Clone"]
    nonclones = [item for item in ordered if item["expected_label"] == "NonClone"]
    labels = {str(item["expected_label"]) for item in ordered}
    if labels != {"Clone", "NonClone"}:
        raise ValueError(f"Good-name population labels must be Clone and NonClone; got {sorted(labels)}")
    if config.experiment == NAME_ONLY:
        return ordered, tuple(str(item["pair_id"]) for item in ordered)
    clone_ids = tuple(str(item["pair_id"]) for item in clones)
    if config.experiment == PAIR_LEVEL_SHUFFLED_GOOD_NAME:
        return clones, assign_sattolo_donors(clone_ids, config.seed, config.dataset, config.language)
    nonclone_ids = tuple(str(item["pair_id"]) for item in nonclones)
    return nonclones, assign_clone_donors(
        nonclone_ids, clone_ids, config.seed, config.dataset, config.language
    )


def _read_mapping_rows(text: str) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Good-name mapping JSON at line {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Good-name mapping row must be an object at line {line_number}")
        rows.append(row)
    return rows


def _write(
    config: RunConfig,
    inputs: dict[str, str],
    prompts: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    assignments: list[dict[str, Any]],
    manifest_hash: str,
    mapping_hash: str,
    selected_count: int,
) -> None:
    if len(prompts) + len(errors) != selected_count:
        raise AssertionError("selected population did not reach success or error output")
    with AtomicDirectory(config.output_dir, replace=config.replace) as staging:
        write_jsonl(staging / "prompts.jsonl", prompts)
        write_jsonl(staging / "errors.jsonl", errors)
        write_jsonl(staging / "assignments.jsonl", assignments)
        outputs = {
            name: (staging / name).read_text(encoding="utf-8")
            for name in ("prompts.jsonl", "errors.jsonl", "assignments.jsonl")
        }
        StepManifest.create(
            step=f"additional_llm_experiment_{config.experiment}",
            configuration={
                "experiment": config.experiment,
                "dataset": config.dataset,
                "language": config.language,
                "seed": config.seed,
                "prompt_variant": "type4_clone_definition_prompt",
                "input_policy": "verified_good_name_variant_and_mapping_only",
            },
            inputs=inputs,
            outputs=outputs,
            counts={"selected": selected_count, "success": len(prompts), "skip": 0, "error": len(errors)},
            strategies={
                "name_only": selected_count if config.experiment == NAME_ONLY else 0,
                "sattolo": selected_count if config.experiment == PAIR_LEVEL_SHUFFLED_GOOD_NAME else 0,
                "seeded_clone_permutation": selected_count if config.experiment == SIMILAR_BUT_WRONG_NAME else 0,
            },
            dependencies={"good_name_manifest": manifest_hash, "good_name_mapping": mapping_hash},
            status="complete_with_errors" if errors else "complete",
        ).write(staging / "manifest.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one additional LLM experiment.")
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--good-name-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _, errors = run(RunConfig(**vars(args)))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
