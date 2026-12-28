"""Rebuild the paper's raw snapshot from two local downloads. No network calls."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from dataset_variants.original import build_original_variant
from dataset_variants.run import default_source_sets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/script"))
from normalize_scb_operator_spacing import normalize_file

DATABASE = "b7207487c06c7318710023e8fae5f5ea74fe1246a0d8f38fa21d8c5bef7bc60b"
ARCHIVE = "d5601ad925dd26b942676cabef88a68b799668f0b6d2d01f0d63db46d2584643"


def verify_file(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"snapshot mismatch for {path}: expected {expected}, observed {digest}")


def restore_scb_snapshot(path, language):
    """Replay file-specific edits. The final SHA-256 must match the saved source manifest."""
    if language == "py" and path.stem in {"Clone44", "Clone45", "Clone46"}:
        lines = path.read_bytes().splitlines(keepends=True)
        lines[5] = b"\t" + lines[5]
        path.write_bytes(b"".join(lines))
    if language != "java" or path.stem not in {
        "Clone52", "Clone130", "Clone212", "Clone282", "Clone517", "Clone682", "Clone735"
    }:
        return
    lines = path.read_bytes().splitlines(keepends=True)
    match path.stem:
        case "Clone52":
            lines[22] = lines[22].replace(b"()", b"();")
        case "Clone130":
            for i in (26, 33):
                lines[i] = lines[i].replace(b"_", b"")
        case "Clone212":
            lines[13] = lines[13].replace(b" || (c == '')", b"")
        case "Clone282":
            lines[29] = lines[29].replace(b"\\w", b"\\\\w")
        case "Clone517":
            del lines[26]
        case "Clone682":
            del lines[9:21]
        case "Clone735":
            del lines[9]
    path.write_bytes(b"".join(lines).replace(b"\r\n", b"\n"))


def prepare(db, archive, work):
    verify_file(db, DATABASE)
    verify_file(archive, ARCHIVE)
    femp = work / "data/femp"
    femp.mkdir(parents=True)
    (femp / "ijadataset.db").symlink_to(db.resolve())
    sources = default_source_sets(work)
    subprocess.run([sys.executable, str(ROOT / "data/femp/src/get_fempdata.py"), str(femp)], check=True)
    hashes = json.loads((ROOT / "data/source_sha256.json").read_text())
    verified = 0
    with ZipFile(archive) as z:
        for source in sources:
            prefix = f"raw/{source.dataset}/{source.language}/"
            for key, digest in hashes.items():
                if not key.startswith(prefix):
                    continue
                dest = source.root / Path(key).name
                if source.dataset == "scb":
                    folder = source.root.relative_to(work / "data/scb")
                    if source.language == "java":
                        folder = Path("Java/Stand Alone Clones")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read((folder / dest.name).as_posix()))
                    normalize_file(dest, dry_run=False)
                    restore_scb_snapshot(dest, source.language)
                verify_file(dest, digest)
                verified += 1
    if verified != 5342:
        raise ValueError(f"expected 5342 source files, verified {verified}")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    out = ROOT / "experiment/output/dataset_variants/original"
    if out.exists():
        raise FileExistsError(out)
    work = ROOT / "build/sources"
    work.parent.mkdir(exist_ok=True)
    work.mkdir()
    sources = prepare(args.database, args.archive, work)
    result = build_original_variant(sources, out)
    frozen = json.loads((ROOT / "data/source_sha256.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["inputs"] != frozen or (result.clone_count, result.nonclone_count, result.error_count) != (5150, 5150, 192):
        raise ValueError(f"input population mismatch: {result}")
    print(result)


if __name__ == "__main__":
    main()
