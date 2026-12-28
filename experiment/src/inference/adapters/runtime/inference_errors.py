from __future__ import annotations

from collections.abc import Mapping

from inference.adapters.runtime.results import canonical_experiment_id


class InferenceErrorFactory:
    def __init__(self, model_name: str, model_path: str) -> None:
        self.model_name = model_name
        self.model_path = model_path

    def record(
        self,
        payload: Mapping[str, object] | None,
        exc: Exception,
        *,
        operation: str,
        category: str,
        record_index: int | None = None,
        task: str | None = None,
        condition: str | None = None,
    ) -> dict[str, object]:
        metadata = payload.get("metadata") if payload is not None else None
        if condition is None and isinstance(metadata, Mapping):
            value = metadata.get("condition")
            condition = value if isinstance(value, str) else None
        details = getattr(exc, "error_details", None)
        error = {
            "schema_version": "1.0",
            "experiment_id": self._safe_experiment_id(payload, condition),
            "record_index": record_index,
            "prompt_id": payload.get("id") if payload is not None else None,
            "task": task if task is not None else payload.get("task") if payload is not None else None,
            "condition": condition,
            "dataset": metadata.get("dataset") if isinstance(metadata, Mapping) else None,
            "language": metadata.get("language") if isinstance(metadata, Mapping) else None,
            "operation": operation,
            "error_category": category,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if isinstance(details, Mapping):
            error["error_details"] = dict(details)
        return error

    def inference(
        self,
        payload: Mapping[str, object],
        exc: Exception,
        task: str | None = None,
        condition: str | None = None,
        record_index: int | None = None,
    ) -> dict[str, object]:
        return self.record(
            payload,
            exc,
            operation="run_model_inference",
            category="inference_error",
            record_index=record_index,
            task=task,
            condition=condition,
        )

    def invalid_result(
        self,
        payload: Mapping[str, object],
        task: str,
        model_text: str,
        condition: str | None = None,
        record_index: int | None = None,
    ) -> dict[str, object]:
        if condition is None:
            metadata = payload.get("metadata")
            if isinstance(metadata, dict):
                value = metadata.get("condition")
                condition = value if isinstance(value, str) else None
        metadata = payload.get("metadata")
        dataset = metadata.get("dataset") if isinstance(metadata, dict) else None
        language = metadata.get("language") if isinstance(metadata, dict) else None
        return {
            "schema_version": "1.0",
            "experiment_id": self._safe_experiment_id(payload, condition),
            "record_index": record_index,
            "prompt_id": payload.get("id"),
            "task": task,
            "condition": condition,
            "dataset": dataset,
            "language": language,
            "operation": "validate_inference_result",
            "error_category": "invalid_model_output",
            "model_name": self.model_name,
            "model_path": self.model_path,
            "error_type": "InvalidInferenceResult",
            "error": f"model output does not satisfy the declared {task} result contract",
            "model_text": model_text,
        }

    @staticmethod
    def _safe_experiment_id(
        payload: Mapping[str, object] | None, condition: str | None
    ) -> str | None:
        if payload is None:
            return None
        try:
            return canonical_experiment_id(payload, condition or "")
        except (TypeError, ValueError):
            return None
