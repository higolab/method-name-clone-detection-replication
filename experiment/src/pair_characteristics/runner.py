from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from pair_characteristics.features import pair_tsed
from pair_characteristics.io import load_mask_pairs
from pair_characteristics.models import AnalysisIssue, MaskPair, PairTsed


FEATURE_FIELDS = (
    "pair_id", "dataset", "language", "expected", "input_hash",
    "parse_strategy", "tsed",
)
IMPLEMENTATION_FILES = ("features.py", "io.py", "models.py", "runner.py")
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class TsedConfig:
    mask_path: Path
    output_dir: Path
    expected_pair_count: int
    workers: int = 1
    reference_path: Path | None = None
    reference_checkpoint: str | None = None


def run_tsed_measurement(config: TsedConfig) -> int:
    _validate_config(config)
    pairs, load_issues, nonblank = load_mask_pairs(config.mask_path)
    errors = [_input_error(issue) for issue in load_issues]
    if len(pairs) != config.expected_pair_count:
        errors.append(
            _cardinality_error(
                config.mask_path, config.expected_pair_count, len(pairs)
            )
        )

    rows: list[PairTsed] = []
    if not errors:
        rows, errors = _measure_pairs(pairs, config.workers)

    reference_comparison: dict[str, object] | None = None
    if not errors and config.reference_path is not None:
        try:
            reference_comparison = compare_tsed_reference(
                config.reference_path, rows, config.reference_checkpoint
            )
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(_error_row(
                "reference_comparison_error",
                "compare_tsed_reference",
                error,
                str(config.reference_path),
            ))

    _write_outputs(
        config,
        rows if not load_issues else [],
        errors,
        nonblank,
        len(pairs),
        reference_comparison,
    )
    return 1 if errors else 0


def _validate_config(config: TsedConfig) -> None:
    if config.workers <= 0:
        raise ValueError("workers must be positive")
    if config.expected_pair_count <= 0:
        raise ValueError("expected_pair_count must be positive")
    if (config.reference_path is None) != (config.reference_checkpoint is None):
        raise ValueError(
            "reference_path and reference_checkpoint must be specified together"
        )
    if not config.mask_path.is_file():
        raise FileNotFoundError(f"Mask input not found: {config.mask_path}")
    protected = (
        "pair_features.csv", "errors.jsonl", "population_flow.csv", "manifest.json"
    )
    existing = [name for name in protected if (config.output_dir / name).exists()]
    if existing:
        raise ValueError(f"output artifacts already exist: {', '.join(existing)}")


def _measure_pairs(
    pairs: list[MaskPair], workers: int
) -> tuple[list[PairTsed], list[dict[str, object]]]:
    if workers == 1:
        results = [_measure_pair(pair) for pair in pairs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_measure_pair, pairs))
    rows = sorted(
        (row for row, error in results if row is not None and error is None),
        key=lambda row: row.pair_id,
    )
    errors = sorted(
        (error for row, error in results if row is None and error is not None),
        key=lambda row: (str(row["pair_id"]), str(row["source"])),
    )
    return rows, errors


def _measure_pair(
    pair: MaskPair,
) -> tuple[PairTsed | None, dict[str, object] | None]:
    try:
        return pair_tsed(pair), None
    except Exception as error:
        return None, _error_row(
            "tsed_measurement_error",
            "measure_mask_pair_tree_edit_similarity",
            error,
            pair.source,
            pair=pair,
        )


def compare_tsed_reference(
    path: Path,
    rows: list[PairTsed],
    checkpoint: str | None = None,
) -> dict[str, object]:
    expected: dict[str, tuple[str, str, bool, str, float]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for source_row in csv.DictReader(stream):
            pair_id = source_row.get("pair_id", "")
            if not pair_id or pair_id in expected:
                raise ValueError(
                    f"reference pair_id must be unique and non-empty: {pair_id!r}"
                )
            expected_value = source_row.get("expected")
            if expected_value not in {"True", "False"}:
                raise ValueError(f"reference expected must be True or False: {pair_id}")
            try:
                tsed = float(source_row["tsed"])
            except (KeyError, ValueError) as error:
                raise ValueError(f"reference TSED is invalid: {pair_id}") from error
            expected[pair_id] = (
                source_row.get("dataset", ""),
                source_row.get("language", ""),
                expected_value == "True",
                source_row.get("parse_strategy", ""),
                tsed,
            )
    actual = {
        row.pair_id: (
            row.dataset,
            row.language,
            row.expected,
            row.parse_strategy,
            row.tsed,
        )
        for row in rows
    }
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        differing = sorted(
            key for key in set(actual) & set(expected) if actual[key] != expected[key]
        )
        raise ValueError(
            "generated TSED rows do not exactly match reference: "
            f"missing={missing[:5]} extra={extra[:5]} differing={differing[:5]}"
        )
    return {
        "status": "exact_match",
        "role": "verification_only",
        "source": {
            "checkpoint": checkpoint,
            "path": str(path),
            "sha256": _sha256(path),
        },
        "row_count": len(rows),
        "compared_fields": [
            "pair_id", "dataset", "language", "expected", "parse_strategy", "tsed"
        ],
    }


def _write_outputs(
    config: TsedConfig,
    rows: list[PairTsed],
    errors: list[dict[str, object]],
    nonblank: int,
    validated_pairs: int,
    reference_comparison: dict[str, object] | None,
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        _write_csv(
            config.output_dir / "pair_features.csv",
            [asdict(row) for row in rows],
            FEATURE_FIELDS,
        )
    _write_jsonl(config.output_dir / "errors.jsonl", errors)
    flow = [
        {"stage": "input_nonblank_rows", "count": nonblank},
        {"stage": "validated_mask_pairs", "count": validated_pairs},
        {"stage": "invalid_input_rows", "count": nonblank - validated_pairs},
        {"stage": "tsed_successes", "count": len(rows)},
        {"stage": "tsed_errors", "count": len(errors)},
    ]
    _write_csv(config.output_dir / "population_flow.csv", flow, ("stage", "count"))
    artifacts = {
        name: _sha256(config.output_dir / name)
        for name in ("errors.jsonl", "population_flow.csv")
    }
    if rows:
        artifacts["pair_features.csv"] = _sha256(
            config.output_dir / "pair_features.csv"
        )
    package_dir = Path(__file__).resolve().parent
    manifest: dict[str, object] = {
        "schema_version": "1.0",
        "analysis": "pair_characteristics",
        "stage": "feature_measurement",
        "operation": "mask_pair_tree_edit_similarity",
        "status": "error" if errors else "complete",
        "inputs": [{"path": str(config.mask_path), "sha256": _sha256(config.mask_path)}],
        "implementation_sources": [
            {
                "path": str((package_dir / name).relative_to(REPO_ROOT)),
                "sha256": _sha256(package_dir / name),
            }
            for name in IMPLEMENTATION_FILES
        ],
        "outputs": artifacts,
        "python": platform.python_version(),
        "dependencies": {
            package: version(package)
            for package in (
                "apted", "tree-sitter", "tree-sitter-c", "tree-sitter-c-sharp",
                "tree-sitter-java", "tree-sitter-python",
            )
        },
        "workers": config.workers,
        "expected_pair_count": config.expected_pair_count,
        "counts": {
            "input_nonblank_rows": nonblank,
            "validated_mask_pairs": validated_pairs,
            "invalid_input_rows": nonblank - validated_pairs,
            "tsed_successes": len(rows),
            "tsed_errors": len(errors),
        },
        "parse_mode": "parse_methods:rewrite",
        "tsed_costs": {"delete": 1.0, "insert": 1.0, "rename": 1.0},
        "normalization": (
            "max(named_ast_node_count_method_0,named_ast_node_count_method_1)"
        ),
    }
    if reference_comparison is not None:
        manifest["reference_comparison"] = reference_comparison
    (config.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _input_error(issue: AnalysisIssue) -> dict[str, object]:
    return {
        "error_category": issue.issue_type,
        "operation": "load_mask_pairs",
        "pair_id": "",
        "dataset": "",
        "language": "",
        "parse_strategy": "tree_sitter:methods",
        "error_type": issue.error_type,
        "source": issue.source,
        "message": issue.message,
    }


def _cardinality_error(path: Path, expected: int, actual: int) -> dict[str, object]:
    return {
        "error_category": "population_cardinality_error",
        "operation": "load_mask_pairs",
        "pair_id": "",
        "dataset": "",
        "language": "",
        "parse_strategy": "tree_sitter:methods",
        "error_type": "InputValidationError",
        "source": str(path),
        "message": f"expected {expected} Mask pairs; found {actual}",
    }


def _error_row(
    category: str,
    operation: str,
    error: Exception,
    source: str,
    *,
    pair: MaskPair | None = None,
) -> dict[str, object]:
    return {
        "error_category": category,
        "operation": operation,
        "pair_id": "" if pair is None else pair.pair_id,
        "dataset": "" if pair is None else pair.dataset,
        "language": "" if pair is None else pair.language,
        "parse_strategy": "tree_sitter:methods",
        "error_type": type(error).__name__,
        "source": source,
        "message": str(error),
    }


def _write_csv(
    path: Path, rows: list[dict[str, object]], fields: tuple[str, ...]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
