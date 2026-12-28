from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math


class NameEmbeddingProtocolError(ValueError):
    pass


class EmbeddingApiError(RuntimeError):
    pass


class EmbeddingResponseAdapterError(ValueError):
    pass


@dataclass(frozen=True)
class EmbeddingResponseItem:
    index: int
    embedding: Sequence[float]


@dataclass(frozen=True)
class EmbeddingResponse:
    model: str
    data: tuple[EmbeddingResponseItem, ...]
    usage: Mapping[str, int] | None


@dataclass(frozen=True)
class ValidatedEmbedding:
    name: str
    model: str
    vector: list[float]
    norm: float


def validate_cached_embeddings(
    rows: Iterable[Mapping[str, object]], embedding_model: str,
) -> tuple[dict[str, ValidatedEmbedding], int | None]:
    validated: dict[str, ValidatedEmbedding] = {}
    dimension: int | None = None
    expected_fields = {"name", "model", "embedding", "norm", "count", "method_ids"}
    for row in rows:
        if set(row) != expected_fields:
            missing = sorted(expected_fields - set(row))
            extra = sorted(set(row) - expected_fields)
            detail = f"missing semantic fields: {', '.join(missing)}" if missing else (
                f"extra semantic fields: {', '.join(extra)}"
            )
            raise NameEmbeddingProtocolError(f"cache row has {detail}")
        item = validate_embedding_row(row, embedding_model, "cache")
        if item.name in validated:
            raise NameEmbeddingProtocolError(f"duplicate cached embedding name: {item.name}")
        dimension = merge_dimension(dimension, item.vector, "cached embedding")
        validated[item.name] = item
    return validated, dimension


def validate_embedding_response(
    response: EmbeddingResponse,
    names: Sequence[str],
    embedding_model: str,
    expected_dimension: int | None,
) -> tuple[dict[str, ValidatedEmbedding], int | None]:
    if response.model != embedding_model:
        raise NameEmbeddingProtocolError(
            f"embedding response model differs from requested model: {response.model}"
        )
    if len(response.data) != len(names):
        raise NameEmbeddingProtocolError(
            f"embedding response cardinality mismatch: expected {len(names)}, got {len(response.data)}"
        )
    if any(type(item.index) is not int for item in response.data):
        raise NameEmbeddingProtocolError("embedding response index is not an integer")
    indexed = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in indexed] != list(range(len(names))):
        raise NameEmbeddingProtocolError("embedding response index sequence is invalid")
    embeddings: dict[str, ValidatedEmbedding] = {}
    dimension = expected_dimension
    for name, item in zip(names, indexed, strict=True):
        vector = validated_vector(item.embedding, "embedding response")
        row: dict[str, object] = {
            "name": name,
            "model": embedding_model,
            "embedding": vector,
            "norm": vector_norm(vector, "embedding response"),
            "count": 1,
            "method_ids": [name],
        }
        embedding = validate_embedding_row(row, embedding_model, "embedding response")
        dimension = merge_dimension(dimension, embedding.vector, "embedding response")
        embeddings[name] = embedding
    return embeddings, dimension


def validate_embedding_row(
    row: Mapping[str, object], embedding_model: str, location: str,
) -> ValidatedEmbedding:
    name = row["name"]
    model = row["model"]
    if not isinstance(name, str) or not name:
        raise NameEmbeddingProtocolError(f"{location} embedding name must be non-empty")
    if model != embedding_model:
        raise NameEmbeddingProtocolError(
            f"{location} embedding has wrong requested model: {model!r}"
        )
    vector = validated_vector(row["embedding"], location)
    norm = vector_norm(vector, location)
    norm_value = row["norm"]
    if type(norm_value) not in {int, float} or not math.isfinite(float(norm_value)):
        raise NameEmbeddingProtocolError(f"{location} embedding norm is non-finite")
    if not math.isclose(float(norm_value), norm, rel_tol=1e-12, abs_tol=1e-12):
        raise NameEmbeddingProtocolError(f"{location} embedding norm disagrees with vector")
    count = row["count"]
    method_ids = row["method_ids"]
    if type(count) is not int or count < 1:
        raise NameEmbeddingProtocolError(f"{location} embedding count must be a positive integer")
    if (
        not isinstance(method_ids, list)
        or len(method_ids) != count
        or any(not isinstance(method_id, str) or not method_id for method_id in method_ids)
        or len(set(method_ids)) != len(method_ids)
    ):
        raise NameEmbeddingProtocolError(f"{location} embedding method_ids do not agree with count")
    return ValidatedEmbedding(name, embedding_model, vector, norm)


def validated_vector(values: object, location: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise NameEmbeddingProtocolError(f"{location} embedding vector is empty")
    if any(type(value) not in {int, float} or not math.isfinite(float(value)) for value in values):
        raise NameEmbeddingProtocolError(f"{location} embedding vector contains non-finite values")
    return [float(value) for value in values]


def vector_norm(vector: Sequence[float], location: str) -> float:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise NameEmbeddingProtocolError(f"{location} embedding has zero norm")
    if not math.isfinite(norm):
        raise NameEmbeddingProtocolError(f"{location} embedding norm is non-finite")
    return norm


def merge_dimension(expected_dimension: int | None, vector: Sequence[float], location: str) -> int:
    dimension = len(vector)
    if expected_dimension is not None and dimension != expected_dimension:
        raise NameEmbeddingProtocolError(
            f"{location} dimensions differ: {dimension} != {expected_dimension}"
        )
    return dimension
