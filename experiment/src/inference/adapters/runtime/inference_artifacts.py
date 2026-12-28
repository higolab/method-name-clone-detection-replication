from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from inference.adapters.runtime.model_runtime import StatusFunc
from inference.adapters.runtime.results import canonical_experiment_id
from inference.adapters.runtime.schema import InferenceResult


@dataclass
class InferenceArtifacts:
    model_name: str
    model_path: str
    model_dir: Path
    log_dir: Path
    print_status: StatusFunc
    _run_id: str | None = None
    _timing_log_path: Path | None = None

    def load_run_id(self) -> str:
        if self._run_id is None:
            self._run_id = uuid4().hex
        return self._run_id

    def load_timing_log_path(self) -> Path:
        if self._timing_log_path is None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            self._timing_log_path = self.log_dir / f"timing_{timestamp}_{self.load_run_id()}.jsonl"
        return self._timing_log_path

    def save_timing_log(
        self,
        input_path: Path | None,
        output_path: Path | None,
        result: InferenceResult,
        duration_seconds: float,
        input_payload: Mapping[str, object],
        record_index: int,
    ) -> Path:
        timing_path = self.load_timing_log_path()
        metadata = result.metadata
        recovery = metadata.get("gemma_oom_recovery")
        load_attempts = recovery.get("load_attempts") if isinstance(recovery, Mapping) else None
        prompt_metadata = input_payload.get("metadata")
        if not isinstance(prompt_metadata, Mapping):
            raise ValueError("timing input metadata must be an object")
        condition = prompt_metadata.get("condition")
        if not isinstance(condition, str) or not condition:
            raise ValueError("timing input condition must be a non-empty string")
        payload = {
            "event": "model_inference",
            "experiment_id": canonical_experiment_id(input_payload, condition),
            "record_index": record_index,
            "prompt_id": input_payload.get("id"),
            "task": input_payload.get("task"),
            "condition": condition,
            "input": {"path": str(input_path) if input_path is not None else None},
            "model": {"name": self.model_name, "path": self.model_path},
            "output_path": str(output_path) if output_path is not None else None,
            "load_seconds": metadata.get("load_seconds"),
            "generation_seconds": metadata.get("generation_seconds"),
            "tp_fallback_seconds": metadata.get("tp_fallback_seconds"),
            "duration_seconds": duration_seconds,
            "load_attempts": load_attempts,
            "tokens": {
                "input": metadata.get("input_tokens"),
                "output": metadata.get("output_tokens"),
                "total": metadata.get("total_tokens"),
            },
        }
        with timing_path.open("a", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False)
            stream.write("\n")
        return timing_path

    def resolve_output_root(self, output_root: Path | None) -> Path:
        if output_root is None:
            return self.log_dir
        if output_root.is_absolute():
            return output_root
        return self.model_dir / output_root

    @staticmethod
    def normalize_output_path(output_name: Path) -> Path:
        if output_name.is_absolute() or ".." in output_name.parts:
            filename = output_name.name
            if filename in ("", ".", ".."):
                raise ValueError("--output must be a file path")
            return Path(filename)
        parts = [part for part in output_name.parts if part not in ("", ".")]
        if not parts:
            raise ValueError("--output must be a file path")
        return Path(*parts)

    def resolve_output_path(self, output_name: Path | None, output_root: Path) -> Path | None:
        if output_name is None:
            return None
        return output_root / self.normalize_output_path(output_name)

    @staticmethod
    def initialize_output(output_path: Path | None) -> None:
        if output_path is None:
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("", encoding="utf-8")

    @staticmethod
    def write_payload(payload: dict[str, object], output_path: Path | None) -> Path | None:
        if output_path is None:
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            return None
        with output_path.open("a", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False)
            stream.write("\n")
        return output_path

    @staticmethod
    def error_output_path(output_path: Path) -> Path:
        return output_path.with_name(f"{output_path.stem}.errors.jsonl")

    @staticmethod
    def partial_output_path(output_path: Path) -> Path:
        return output_path.with_name(f"{output_path.stem}.partial{output_path.suffix}")

    def write_errors(
        self, output_path: Path | None, errors: list[dict[str, object]]
    ) -> Path | None:
        if output_path is not None:
            path = self.error_output_path(output_path)
        elif errors:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            path = self.log_dir / f"errors_{self.load_run_id()}.jsonl"
        else:
            return None
        self.atomic_write_jsonl(path, errors)
        if errors:
            self.print_status(f"wrote error JSONL: {path}")
        return path

    @staticmethod
    def read_jsonl_rows(
        path: Path,
    ) -> tuple[list[tuple[int, dict[str, object]]], list[tuple[int, Exception]]]:
        records: list[tuple[int, dict[str, object]]] = []
        errors: list[tuple[int, Exception]] = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("JSONL row must be an object")
                    records.append((line_number, value))
                except (TypeError, ValueError) as exc:
                    errors.append((line_number, exc))
        return records, errors

    @staticmethod
    def atomic_write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_name = stream.name
                for record in records:
                    json.dump(record, stream, ensure_ascii=False)
                    stream.write("\n")
            os.replace(temporary_name, path)
            temporary_name = None
        finally:
            if temporary_name is not None:
                Path(temporary_name).unlink(missing_ok=True)
