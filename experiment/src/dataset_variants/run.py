from __future__ import annotations

import argparse
import json
from pathlib import Path

from .mask import build_mask_variant
from .original import (
    DEFAULT_NONCLONE_SEED,
    ParseContext,
    SourceMetadataPolicy,
    SourceSet,
    build_original_variant,
)


def default_source_sets(repo_root: Path) -> tuple[SourceSet, ...]:
    data = repo_root / "data"
    return (
        SourceSet(
            "femp", "java", data / "femp" / "Java", ParseContext.COMPILATION_UNIT
        ),
        SourceSet(
            "scb",
            "c",
            data / "scb" / "C" / "Stand Alone CLones",
            ParseContext.COMPILATION_UNIT,
            include_extensionless=True,
            metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
        ),
        SourceSet(
            "scb",
            "cs",
            data / "scb" / "CS" / "Stand alone CLones",
            ParseContext.CLASS_MEMBER_FRAGMENT,
            include_extensionless=True,
            metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
        ),
        SourceSet(
            "scb",
            "java",
            data / "scb" / "Java" / "StandAloneClones",
            ParseContext.COMPILATION_UNIT,
            metadata_policy=SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER,
        ),
        SourceSet(
            "scb",
            "py",
            data / "scb" / "Python" / "Stand alone clones",
            ParseContext.COMPILATION_UNIT,
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build canonical method-pair dataset variants."
    )
    subparsers = parser.add_subparsers(dest="step", required=True)
    original = subparsers.add_parser("original")
    original.add_argument("--repo-root", type=Path, default=Path("."))
    original.add_argument("--seed", type=int, default=DEFAULT_NONCLONE_SEED)
    original.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiment/output/dataset_variants/original"),
    )
    original.add_argument("--replace", action="store_true")

    mask = subparsers.add_parser("mask")
    mask.add_argument(
        "--original-dir",
        type=Path,
        default=Path("experiment/output/dataset_variants/original"),
    )
    mask.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiment/output/dataset_variants/mask"),
    )
    mask.add_argument("--replace", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.step == "original":
        repo_root = args.repo_root.resolve()
        output_dir = (
            args.output_dir
            if args.output_dir.is_absolute()
            else repo_root / args.output_dir
        )
        result = build_original_variant(
            default_source_sets(repo_root),
            output_dir,
            seed=args.seed,
            replace=args.replace,
        )
        print(
            json.dumps(
                {
                    "condition": "original",
                    "clone": result.clone_count,
                    "nonclone": result.nonclone_count,
                    "error": result.error_count,
                    "output_dir": str(result.output_dir),
                },
                sort_keys=True,
            )
        )
    else:
        result = build_mask_variant(
            args.original_dir,
            args.output_dir,
            replace=args.replace,
        )
        print(
            json.dumps(
                {
                    "condition": "mask",
                    "records": result.record_count,
                    "error": result.error_count,
                    "output_dir": str(result.output_dir),
                },
                sort_keys=True,
            )
        )
    return 1 if result.error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
