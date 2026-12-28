from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

ENV_PATH = Path(__file__).resolve().parents[4] / "env/.env"
ENDPOINT = "/v1/embeddings"


def load_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_PATH.is_file():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({key: value for key, value in os.environ.items() if key in values})
    return values


def model() -> str:
    value = load_env().get("OPENAI_EMBEDDING_MODEL")
    if not value:
        raise RuntimeError(f"OPENAI_EMBEDDING_MODEL is missing: {ENV_PATH}")
    return value


def client():
    from openai import OpenAI
    api_key = load_env().get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(f"OPENAI_API_KEY is missing: {ENV_PATH}")
    return OpenAI(api_key=api_key)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_requests(names: list[str], work_dir: Path, request_size: int = 128) -> None:
    work_dir.mkdir(parents=True, exist_ok=False)
    requests = []
    manifest = []
    for index in range(0, len(names), request_size):
        batch = names[index:index + request_size]
        custom_id = f"original-embedding-{index // request_size:06d}"
        request = {"custom_id": custom_id, "method": "POST", "url": ENDPOINT,
                   "body": {"model": model(), "input": batch}}
        requests.append(request)
        manifest.append({"custom_id": custom_id, "names": batch})
    (work_dir / "input.jsonl").write_text("".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8")
    (work_dir / "manifest.json").write_text(json.dumps({"model": model(), "endpoint": ENDPOINT, "request_count": len(requests), "name_count": len(names), "names": names}, indent=2) + "\n", encoding="utf-8")


def submit(work_dir: Path) -> dict[str, Any]:
    api = client()
    with (work_dir / "input.jsonl").open("rb") as stream:
        uploaded = api.files.create(file=stream, purpose="batch")
    batch = api.batches.create(input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window="24h")
    state = {"id": batch.id, "input_file_id": uploaded.id, "status": batch.status, "model": model()}
    (work_dir / "batch.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def status(work_dir: Path) -> dict[str, Any]:
    state = json.loads((work_dir / "batch.json").read_text(encoding="utf-8"))
    batch = client().batches.retrieve(state["id"])
    result = {"id": batch.id, "status": batch.status, "output_file_id": getattr(batch, "output_file_id", None), "error_file_id": getattr(batch, "error_file_id", None)}
    state.update(result)
    (work_dir / "batch.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return result


def download(work_dir: Path) -> None:
    state = json.loads((work_dir / "batch.json").read_text(encoding="utf-8"))
    api = client()
    for field, filename in (("output_file_id", "output.jsonl"), ("error_file_id", "error.jsonl")):
        file_id = state.get(field)
        if file_id:
            content = api.files.content(file_id).content
            (work_dir / filename).write_bytes(content)
