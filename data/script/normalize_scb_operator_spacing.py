#!/usr/bin/env python3
"""Normalize SCB operator spacing with reproducible byte replacements.

This script records the simple dataset cleanup rules that were applied while
investigating tree-sitter parse errors. It intentionally performs byte-level
replacement so it can process source files with mixed or unknown encodings.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

STANDALONE_DIRS = (
    Path("data/scb/C/Stand Alone CLones"),
    Path("data/scb/CS/Stand alone CLones"),
    Path("data/scb/Java/StandAloneClones"),
    Path("data/scb/Python/Stand alone clones"),
)

REPLACEMENTS = (
    (b"! =", b"!="),
    (b"= >", b"=>"),
    (b"< =", b"<="),
    (b"> =", b">="),
    (b"/ /", b"//"),
    (b"< <", b"<<"),
    (b"> >", b">>"),
)


@dataclass(frozen=True)
class FileChange:
    path: Path
    counts: tuple[int, ...]

    @property
    def changed(self) -> bool:
        return any(self.counts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize easy operator-spacing artifacts in SCB source files."
    )
    parser.add_argument(
        "--scope",
        choices=("standalone", "all-scb"),
        default="standalone",
        help="Target only Stand Alone clone inputs, or every file under data/scb.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without modifying files.",
    )
    parser.add_argument(
        "--report",
        default="data/script/scb_operator_spacing_report.md",
        help="Markdown report path, relative to the repository root.",
    )
    return parser.parse_args()


def iter_files(scope: str) -> list[Path]:
    if scope == "all-scb":
        roots = (Path("data/scb"),)
    else:
        roots = STANDALONE_DIRS

    files: list[Path] = []
    for root in roots:
        full_root = REPO_ROOT / root
        if not full_root.exists():
            continue
        files.extend(path for path in full_root.rglob("*") if path.is_file())
    return sorted(files)


def normalize_file(path: Path, dry_run: bool) -> FileChange:
    data = path.read_bytes()
    counts: list[int] = []
    normalized = data

    for before, after in REPLACEMENTS:
        total_count = 0
        while True:
            count = normalized.count(before)
            if not count:
                break
            total_count += count
            normalized = normalized.replace(before, after)
        counts.append(total_count)

    if normalized != data and not dry_run:
        path.write_bytes(normalized)

    return FileChange(path=path, counts=tuple(counts))


def format_rule(before: bytes, after: bytes) -> str:
    return f"`{before.decode('ascii')}` -> `{after.decode('ascii')}`"


def render_report(changes: list[FileChange], scope: str, dry_run: bool) -> str:
    changed = [change for change in changes if change.changed]
    totals = [
        sum(change.counts[index] for change in changes)
        for index in range(len(REPLACEMENTS))
    ]

    lines = [
        "# SCB operator spacing normalization report",
        "",
        "- Meaning: this is the report for this script execution, not a diff against the original archive.",
        f"- Scope: `{scope}`",
        f"- Mode: `{'dry-run' if dry_run else 'write'}`",
        f"- Files scanned: {len(changes)}",
        f"- Files changed: {len(changed)}",
        "",
        "## Replacement totals",
        "",
        "| Rule | Count |",
        "|---|---:|",
    ]
    for (before, after), total in zip(REPLACEMENTS, totals):
        lines.append(f"| {format_rule(before, after)} | {total} |")

    lines.extend(["", "## Changed files", ""])

    if not changed:
        lines.append("No files changed.")
        lines.append("")
        return "\n".join(lines)

    header_rules = [format_rule(before, after) for before, after in REPLACEMENTS]
    lines.append("| File | " + " | ".join(header_rules) + " |")
    lines.append("|---|" + "|".join("---:" for _ in REPLACEMENTS) + "|")
    for change in changed:
        rel_path = change.path.relative_to(REPO_ROOT)
        counts = " | ".join(str(count) for count in change.counts)
        lines.append(f"| `{rel_path}` | {counts} |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    changes = [normalize_file(path, args.dry_run) for path in iter_files(args.scope)]

    report_path = REPO_ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(changes, args.scope, args.dry_run),
        encoding="utf-8",
    )

    files_changed = sum(1 for change in changes if change.changed)
    total_replacements = sum(sum(change.counts) for change in changes)
    mode = "would_change" if args.dry_run else "changed"
    print(f"files_scanned={len(changes)}")
    print(f"files_{mode}={files_changed}")
    print(f"replacements={total_replacements}")
    if report_path.is_relative_to(REPO_ROOT):
        display_report = report_path.relative_to(REPO_ROOT)
    else:
        display_report = report_path
    print(f"report={display_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
