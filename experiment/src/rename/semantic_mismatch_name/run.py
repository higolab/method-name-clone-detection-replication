from __future__ import annotations

import argparse
from pathlib import Path

from .models import SemanticMismatchApplyConfig, SemanticMismatchSelectionConfig
from .selection_run import run_semantic_mismatch_selection
from .variant_run import run_semantic_mismatch_apply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select or apply semantic-mismatch method names.")
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    select.add_argument("--dataset", required=True)
    select.add_argument("--language", required=True)
    select.add_argument("--embedding-model", required=True)
    select.add_argument("--name-pool-dir", required=True, type=Path)
    select.add_argument("--output-dir", required=True, type=Path)
    select.add_argument("--seed", type=int, default=0)
    select.add_argument("--bottom-fraction", type=float, default=0.25)
    select.add_argument("--max-name-uses", type=int)
    select.add_argument("--replace", action="store_true")
    apply = commands.add_parser("apply")
    apply.add_argument("--dataset", required=True)
    apply.add_argument("--language", required=True)
    apply.add_argument("--embedding-model", required=True)
    apply.add_argument("--mask-dir", required=True, type=Path)
    apply.add_argument("--selection-dir", required=True, type=Path)
    apply.add_argument("--output-dir", type=Path)
    apply.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.command == "apply" and args.output_dir is None:
        args.output_dir = (
            Path("experiment/output/dataset_variants/semantic_mismatch_name")
            / args.dataset / args.language
        )
    return args


def main() -> int:
    args = parse_args()
    if args.command == "select":
        result = run_semantic_mismatch_selection(SemanticMismatchSelectionConfig(
            args.dataset, args.language, args.embedding_model, args.name_pool_dir, args.output_dir,
            args.seed, args.bottom_fraction, args.max_name_uses, args.replace,
        ))
    else:
        result = run_semantic_mismatch_apply(SemanticMismatchApplyConfig(
            args.dataset, args.language, args.embedding_model, args.mask_dir, args.selection_dir,
            args.output_dir, args.replace,
        ))
    return 1 if result.error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
