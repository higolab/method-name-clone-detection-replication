from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inference.adapters.runtime.results import canonical_reused_result, canonical_experiment_id
from lib.data import read_jsonl

from .prompts import build_method_naming_record


class GoodNameResultError(ValueError):
    pass


@dataclass(frozen=True)
class ResolvedGoodNameResults:
    names: dict[str, str]
    model_name: str
    model_path: str


def resolve_good_name_results(
    records: list[dict[str, Any]],
    dataset: str,
    language: str,
    upstream_manifest_hash: str,
    results_path: Path,
) -> ResolvedGoodNameResults:
    prompts = _expected_method_naming_prompts(
        records, dataset, language, upstream_manifest_hash
    )
    result_rows = list(read_jsonl(results_path))
    model_name, model_path = _single_model_identity(result_rows)
    resolved: dict[str, str] = {}
    for result in result_rows:
        try:
            method_id = canonical_experiment_id(result, "mask")
        except ValueError as exc:
            raise GoodNameResultError(f"invalid method-naming result identity: {exc}") from exc
        if method_id in resolved:
            raise GoodNameResultError(f"duplicate method-naming result: {method_id}")
        prompt = prompts.get(method_id)
        if prompt is None:
            raise GoodNameResultError(f"extra method-naming result: {method_id}")
        try:
            normalized = canonical_good_name_result(
                result,
                prompt,
                model_name,
                model_path,
            )
        except ValueError as exc:
            raise GoodNameResultError(f"invalid method-naming result: {exc}") from exc
        text = normalized["text"]
        if not isinstance(text, str):
            raise AssertionError("validated method-naming result text must be a string")
        resolved[method_id] = text.strip()
    missing = sorted(set(prompts) - set(resolved))
    if missing:
        raise GoodNameResultError(f"missing method-naming results: {', '.join(missing)}")
    return ResolvedGoodNameResults(resolved, model_name, model_path)


def canonical_good_name_result(
    result: dict[str, Any],
    prompt: dict[str, object],
    model_name: str,
    model_path: str,
) -> dict[str, object]:
    validation_prompt = prompt
    metadata = result.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("method-naming result metadata must be an object")
    provenance = metadata.get("patch_provenance")
    if provenance is not None:
        expected_provenance = {
            "operation": "import_user_supplied_completed_response",
            "confirmed_same_model": True,
            "confirmed_same_prompt": True,
            "response_envelope_available": False,
        }
        if provenance != expected_provenance:
            raise ValueError(
                "completed response patch provenance does not match the declared operation"
            )
        generation_config = result.get("generation_config")
        if not isinstance(generation_config, dict):
            raise ValueError(
                "completed response patch generation_config must be an object"
            )
        validation_prompt = {
            **prompt,
            "generation_config": dict(generation_config),
        }
    return canonical_reused_result(
        result,
        validation_prompt,
        "mask",
        "method_naming",
        model_name,
        model_path,
    )

def _expected_method_naming_prompts(
    records: list[dict[str, Any]],
    dataset: str,
    language: str,
    upstream_manifest_hash: str,
) -> dict[str, dict[str, object]]:
    prompts: dict[str, dict[str, object]] = {}
    for record in records:
        if record["dataset"] != dataset or record["language"] != language:
            raise GoodNameResultError("selected canonical records do not match requested dataset/language")
        if record["expected_label"] != "Clone":
            continue
        for method in record["methods"]:
            try:
                prompt = build_method_naming_record(record, method, upstream_manifest_hash).to_dict()
            except ValueError as exc:
                raise GoodNameResultError(f"invalid expected method-naming prompt: {exc}") from exc
            method_id = str(prompt["metadata"]["id"])
            if method_id in prompts:
                raise GoodNameResultError(f"duplicate expected Clone method ID: {method_id}")
            prompts[method_id] = prompt
    if not prompts:
        raise GoodNameResultError("selected canonical records contain no Clone methods")
    return prompts


def _single_model_identity(rows: list[dict[str, Any]]) -> tuple[str, str]:
    identities: set[tuple[str, str]] = set()
    for row in rows:
        model_name = row.get("model_name")
        model_path = row.get("model_path")
        if not isinstance(model_name, str) or not model_name:
            raise GoodNameResultError("method-naming result model_name must be a non-empty string")
        if not isinstance(model_path, str) or not model_path:
            raise GoodNameResultError("method-naming result model_path must be a non-empty string")
        identities.add((model_name, model_path))
    if len(identities) != 1:
        raise GoodNameResultError("method-naming results must have one consistent model_name/model_path")
    return next(iter(identities))
