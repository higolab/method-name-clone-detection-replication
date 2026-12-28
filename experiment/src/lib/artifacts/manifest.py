from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping
from uuid import uuid4


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class StepManifest:
    schema_version: str
    run_id: str
    step: str
    status: str
    created_at: str
    git_commit: str | None
    configuration: dict[str, Any]
    inputs: dict[str, str]
    outputs: dict[str, str]
    counts: dict[str, int]
    strategies: dict[str, int]
    dependencies: dict[str, str]

    @classmethod
    def create(
        cls,
        *,
        step: str,
        configuration: Mapping[str, Any],
        inputs: Mapping[str, str],
        input_hashes: Mapping[str, str] | None = None,
        outputs: Mapping[str, str],
        counts: Mapping[str, int],
        strategies: Mapping[str, int],
        dependencies: Mapping[str, str] | None = None,
        status: str | None = None,
    ) -> "StepManifest":
        resolved_status = status or ("failed" if counts.get("error", 0) else "complete")
        resolved_inputs = {path: sha256_text(value) for path, value in sorted(inputs.items())}
        for path, digest in sorted((input_hashes or {}).items()):
            previous = resolved_inputs.get(path)
            if previous is not None and previous != digest:
                raise ValueError(f"input content and precomputed hash disagree: {path}")
            resolved_inputs[path] = digest
        return cls(
            "1.0",
            uuid4().hex,
            step,
            resolved_status,
            datetime.now(timezone.utc).isoformat(),
            _git_commit(),
            dict(configuration),
            resolved_inputs,
            {path: sha256_text(value) for path, value in sorted(outputs.items())},
            dict(counts),
            dict(strategies),
            dict(dependencies or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        stable = {
            name: value[name]
            for name in (
                "schema_version", "step", "status", "configuration", "inputs", "outputs",
                "counts", "strategies", "dependencies",
            )
        }
        value["content_hash"] = sha256_text(json.dumps(
            stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ))
        return value

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


class AtomicDirectory:
    def __init__(self, target: Path, *, replace: bool = False) -> None:
        self.target = target
        self.replace = replace
        self.staging: Path | None = None

    def __enter__(self) -> Path:
        if self.target.exists() and not self.replace:
            raise FileExistsError(self.target)
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(
            tempfile.mkdtemp(prefix=f".{self.target.name}.building-", dir=self.target.parent)
        )
        return self.staging

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if self.staging is None:
            return False
        if exc_type is not None:
            shutil.rmtree(self.staging, ignore_errors=True)
            return False
        backup: Path | None = None
        try:
            if self.target.exists():
                backup = self.target.parent / f".{self.target.name}.backup-{uuid4().hex}"
                os.replace(self.target, backup)
            os.replace(self.staging, self.target)
        except Exception:
            if backup is not None and backup.exists() and not self.target.exists():
                os.replace(backup, self.target)
            raise
        finally:
            if backup is not None and backup.exists():
                shutil.rmtree(backup)
        return False


def _git_commit() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None
