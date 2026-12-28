from __future__ import annotations

import argparse
from pathlib import Path
import sys

from pair_characteristics.runner import TsedConfig, run_tsed_measurement


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MASK_PATH = REPO_ROOT / "experiment/output/dataset_variants/mask/records.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Mask-pair tree edit similarity from method ASTs."
    )
    parser.add_argument("--mask-input", type=Path, default=DEFAULT_MASK_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-pair-count", type=int, default=10_300)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reference-pair-features", type=Path)
    parser.add_argument("--reference-checkpoint")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run_tsed_measurement(TsedConfig(
            mask_path=args.mask_input,
            output_dir=args.output_dir,
            expected_pair_count=args.expected_pair_count,
            workers=args.workers,
            reference_path=args.reference_pair_features,
            reference_checkpoint=args.reference_checkpoint,
        ))
    except (FileNotFoundError, OSError, UnicodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
