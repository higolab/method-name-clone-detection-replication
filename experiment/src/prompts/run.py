from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from lib.artifacts import AtomicDirectory, StepManifest
from lib.data import read_complete_variant_records, write_jsonl
from prompts.clone_detection.builder import build_clone_detection_records
from rename.good_name.prompts import build_method_naming_record


@dataclass(frozen=True)
class PromptRunResult:
    success_count: int
    error_count: int
    output_dir: Path


@dataclass(frozen=True)
class CloneDetectionRunConfig:
    dataset: str
    language: str
    condition: str
    variant_dir: Path
    output_dir: Path
    replace: bool = False


@dataclass(frozen=True)
class MethodNamingRunConfig:
    dataset: str
    language: str
    condition: str
    variant_dir: Path
    output_dir: Path
    replace: bool = False


CLONE_DETECTION_CONDITIONS = (
    "original", "mask", "good_name", "semantic_mismatch_name",
)


@dataclass(frozen=True)
class CloneDetectionBatchConfig:
    dataset: str
    language: str
    variant_root: Path
    variants: tuple[tuple[str, Path], ...]
    output_root: Path
    replace: bool = False

def run_method_naming_prompts(config: MethodNamingRunConfig) -> PromptRunResult:
    if config.condition != "mask":
        raise ValueError("method-naming prompt condition must be mask")
    variant = read_complete_variant_records(
        config.variant_dir, config.dataset, config.language, config.condition
    )
    prompts = [
        build_method_naming_record(record, method, variant.manifest_hash).to_dict()
        for record in variant.records
        if record["expected_label"] == "Clone"
        for method in record["methods"]
    ]
    _require_unique_ids(
        (str(item["metadata"]["id"]) for item in prompts),
        "method-naming source method IDs",
    )
    return _write_prompt_output(
        config.output_dir,
        config.replace,
        "method_naming_prompts",
        config,
        variant.inputs,
        prompts,
        variant.manifest_hash,
    )


def _prepare_clone_detection_prompts(
    config: CloneDetectionRunConfig,
) -> tuple[
    dict[str, str],
    list[dict[str, object]],
    str,
]:
    variant = read_complete_variant_records(
        config.variant_dir, config.dataset, config.language, config.condition
    )
    prompts = [
        prompt.to_dict()
        for record in variant.records
        for prompt in build_clone_detection_records(record, variant.manifest_hash)
    ]
    _require_unique_ids((str(item["metadata"]["id"]) for item in prompts), "pair IDs")
    return variant.inputs, prompts, variant.manifest_hash


def run_clone_detection_prompts(config: CloneDetectionRunConfig) -> PromptRunResult:
    inputs, prompts, dependency = _prepare_clone_detection_prompts(config)
    return _write_prompt_output(
        config.output_dir,
        config.replace,
        "clone_detection_prompts",
        config,
        inputs,
        prompts,
        dependency,
    )


def run_clone_detection_prompt_batch(
    config: CloneDetectionBatchConfig,
) -> tuple[PromptRunResult, ...]:
    actual_conditions = tuple(condition for condition, _ in config.variants)
    if actual_conditions != CLONE_DETECTION_CONDITIONS:
        raise ValueError(
            "clone-detection batch requires exactly these conditions in order: "
            + ", ".join(CLONE_DETECTION_CONDITIONS)
        )
    variant_root = config.variant_root.resolve()
    for condition, variant_dir in config.variants:
        if not variant_dir.resolve().is_relative_to(variant_root):
            raise ValueError(
                f"variant directory must be under dataset variant root: {condition}={variant_dir}"
            )
    destinations = tuple(
        config.output_root / config.dataset / config.language / condition
        for condition in CLONE_DETECTION_CONDITIONS
    )
    if not config.replace:
        existing = [path for path in destinations if path.exists()]
        if existing:
            raise FileExistsError(f"prompt output already exists: {existing[0]}")
    run_configs = tuple(
        CloneDetectionRunConfig(
            dataset=config.dataset,
            language=config.language,
            condition=condition,
            variant_dir=variant_dir,
            output_dir=output_dir,
            replace=config.replace,
        )
        for (condition, variant_dir), output_dir in zip(config.variants, destinations, strict=True)
    )
    prepared = tuple(_prepare_clone_detection_prompts(run_config) for run_config in run_configs)
    results = []
    for run_config, prepared_output in zip(run_configs, prepared, strict=True):
        inputs, prompts, dependency = prepared_output
        results.append(_write_prompt_output(
            run_config.output_dir,
            run_config.replace,
            "clone_detection_prompts",
            run_config,
            inputs,
            prompts,
            dependency,
        ))
    return tuple(results)


def _require_unique_ids(ids: object, label: str) -> None:
    seen: set[str] = set()
    for identifier in ids:
        if identifier in seen:
            raise ValueError(f"duplicate {label}: {identifier}")
        seen.add(identifier)


def _write_prompt_output(
    output_dir: Path,
    replace: bool,
    step: str,
    config: CloneDetectionRunConfig | MethodNamingRunConfig,
    inputs: dict[str, str],
    records: list[dict[str, object]],
    dependency: str,
) -> PromptRunResult:
    with AtomicDirectory(output_dir, replace=replace) as staging:
        write_jsonl(staging / "prompts.jsonl", records)
        write_jsonl(staging / "errors.jsonl", [])
        prompt_text = (staging / "prompts.jsonl").read_text(encoding="utf-8")
        error_text = (staging / "errors.jsonl").read_text(encoding="utf-8")
        StepManifest.create(
            step=step,
            configuration={name: str(value) for name, value in vars(config).items()},
            inputs=inputs,
            outputs={"prompts.jsonl": prompt_text, "errors.jsonl": error_text},
            counts={"success": len(records), "skip": 0, "error": 0},
            strategies={},
            dependencies={"upstream_manifest": dependency},
        ).write(staging / "manifest.json")
    return PromptRunResult(len(records), 0, output_dir)


def _parse_variant_argument(value: str, variant_root: Path) -> tuple[str, Path]:
    condition, separator, relative = value.partition("=")
    if not separator or not condition or not relative:
        raise ValueError("variant must use CONDITION=RELATIVE_PATH")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("variant path must be relative to dataset variant root")
    return condition, variant_root / relative_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate versioned experiment prompt records.")
    subparsers = parser.add_subparsers(dest="task", required=True)
    for task in ("clone-detection", "method-naming"):
        command = subparsers.add_parser(task)
        command.add_argument("--dataset", required=True)
        command.add_argument("--language", required=True)
        command.add_argument("--condition", required=True)
        command.add_argument("--variant-dir", required=True, type=Path)
        command.add_argument("--output-dir", required=True, type=Path)
        command.add_argument("--replace", action="store_true")

    batch = subparsers.add_parser("clone-detection-batch")
    batch.add_argument("--dataset", required=True)
    batch.add_argument("--language", required=True)
    batch.add_argument("--variant-root", required=True, type=Path)
    batch.add_argument("--variant", required=True, action="append")
    batch.add_argument("--output-root", required=True, type=Path)
    batch.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.task == "clone-detection-batch":
        args.variants = tuple(
            _parse_variant_argument(value, args.variant_root) for value in args.variant
        )
    return args


def main() -> int:
    args = parse_args()
    if args.task == "clone-detection-batch":
        results = run_clone_detection_prompt_batch(CloneDetectionBatchConfig(
            dataset=args.dataset,
            language=args.language,
            variant_root=args.variant_root,
            variants=args.variants,
            output_root=args.output_root,
            replace=args.replace,
        ))
        return 1 if any(result.error_count for result in results) else 0
    config_type = (
        CloneDetectionRunConfig if args.task == "clone-detection" else MethodNamingRunConfig
    )
    result = config_type(
        args.dataset,
        args.language,
        args.condition,
        args.variant_dir,
        args.output_dir,
        args.replace,
    )
    return 1 if (
        run_clone_detection_prompts(result).error_count
        if args.task == "clone-detection"
        else run_method_naming_prompts(result).error_count
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
