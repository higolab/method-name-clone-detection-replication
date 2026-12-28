from __future__ import annotations

from collections import Counter
import math
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Mapping

from lib.artifacts import AtomicDirectory
import numpy as np

from rename.good_name.embedding_artifacts import CompleteNamePoolInput, read_complete_name_pool_input
from rename.good_name.embedding_validation import NameEmbeddingProtocolError

from .models import SemanticMismatchRunResult, SemanticMismatchSelectionConfig
from .select import MismatchSelectionError, choose_semantic_mismatch_name
from .selection_artifacts import (
    selection_configuration,
    selection_method_error,
    selection_stage_error,
    write_selection_artifact,
)


@dataclass(frozen=True)
class CosineSimilarityMatrix:
    names: tuple[str, ...]
    values: np.ndarray
    indices: Mapping[str, int]

    def similarities_for(self, name: str) -> dict[str, float]:
        try:
            row = self.values[self.indices[name]]
        except KeyError as exc:
            raise NameEmbeddingProtocolError(
                f"similarity matrix has no embedding name: {name}"
            ) from exc
        return {
            candidate_name: float(row[index])
            for index, candidate_name in enumerate(self.names)
        }


def build_cosine_similarity_matrix(
    name_pool: CompleteNamePoolInput,
) -> CosineSimilarityMatrix:
    names = tuple(str(row["name"]) for row in name_pool.unique_rows)
    if names != tuple(sorted(names)) or len(set(names)) != len(names):
        raise NameEmbeddingProtocolError(
            "name-pool unique names must be unique and sorted before matrix construction"
        )
    vectors = np.asarray(
        [name_pool.embeddings[name].vector for name in names], dtype=np.float64
    )
    norms = np.asarray(
        [name_pool.embeddings[name].norm for name in names], dtype=np.float64
    )
    if vectors.shape != (len(names), name_pool.dimension):
        raise NameEmbeddingProtocolError("embedding matrix shape differs from name pool")
    similarities = np.divide(vectors @ vectors.T, np.multiply.outer(norms, norms))
    if not np.isfinite(similarities).all():
        raise NameEmbeddingProtocolError("cosine similarity matrix contains non-finite values")
    return CosineSimilarityMatrix(
        names, similarities, {name: index for index, name in enumerate(names)}
    )


def run_semantic_mismatch_selection(
    config: SemanticMismatchSelectionConfig,
) -> SemanticMismatchRunResult:
    validate_selection_config(config)
    with AtomicDirectory(config.output_dir, replace=config.replace) as staging:
        try:
            name_pool = read_complete_name_pool_input(
                config.name_pool_dir, config.dataset, config.language, config.embedding_model
            )
        except NameEmbeddingProtocolError as exc:
            errors = [selection_stage_error(config, "read_complete_name_pool", exc)]
            write_selection_artifact(
                staging, selection_configuration(config, None, None), {}, {}, [], errors
            )
            return SemanticMismatchRunResult(0, len(errors), config.output_dir)

        similarity_matrix = build_cosine_similarity_matrix(name_pool)
        usage_cap = config.max_name_uses
        if usage_cap is None:
            usage_cap = max(1, math.ceil(len(name_pool.method_rows) / len(name_pool.unique_rows)))
        rng = random.Random(config.seed)
        usage_counts: Counter[str] = Counter()
        selections: list[dict[str, object]] = []
        errors: list[dict[str, object]] = []
        for method in name_pool.method_rows:
            try:
                good_name = method["good_name"]
                if not isinstance(good_name, str):
                    raise AssertionError(
                        "validated name-pool method rows must have string names"
                    )
                selections.append(select_method(
                    method,
                    similarity_matrix.similarities_for(good_name),
                    name_pool.dimension,
                    rng, usage_counts, usage_cap, config,
                ))
            except MismatchSelectionError as exc:
                errors.append(selection_method_error(config, method, exc))
        write_selection_artifact(
            staging,
            selection_configuration(config, name_pool, usage_cap),
            name_pool.inputs,
            {"name_pool_manifest": name_pool.manifest_hash},
            selections,
            errors,
        )
        return SemanticMismatchRunResult(len(selections), len(errors), config.output_dir)


def validate_selection_config(config: SemanticMismatchSelectionConfig) -> None:
    if any(not isinstance(value, str) or not value for value in (
        config.dataset, config.language, config.embedding_model,
    )):
        raise ValueError("dataset, language, and embedding_model must be non-empty strings")
    if not isinstance(config.name_pool_dir, Path) or not isinstance(config.output_dir, Path):
        raise ValueError("name_pool_dir and output_dir must be paths")
    if type(config.seed) is not int:
        raise ValueError("seed must be a non-boolean integer")
    if type(config.bottom_fraction) not in {int, float} or not math.isfinite(float(config.bottom_fraction)):
        raise ValueError("bottom_fraction must be a finite non-boolean number")
    if not 0.0 < float(config.bottom_fraction) <= 1.0:
        raise ValueError("bottom_fraction must be in (0, 1]")
    if config.max_name_uses is not None and (
        type(config.max_name_uses) is not int or config.max_name_uses < 1
    ):
        raise ValueError("max_name_uses must be None or a positive non-boolean integer")
    if type(config.replace) is not bool:
        raise ValueError("replace must be a boolean")


def select_method(
    method: Mapping[str, object],
    similarities: Mapping[str, float],
    dimension: int,
    rng: random.Random,
    usage_counts: Counter[str],
    usage_cap: int,
    config: SemanticMismatchSelectionConfig,
) -> dict[str, object]:
    method_id = method["method_id"]
    good_name = method["good_name"]
    if not isinstance(method_id, str) or not isinstance(good_name, str):
        raise AssertionError("validated name-pool method rows must have string IDs and names")
    selected_name, metadata = choose_semantic_mismatch_name(
        rng=rng,
        good_name=good_name,
        similarities=similarities,
        usage_counts=usage_counts,
        max_name_uses=usage_cap,
        bottom_fraction=float(config.bottom_fraction),
    )
    source_pair_id = method["source_pair_id"]
    source_method_index = method["source_method_index"]
    if not isinstance(source_pair_id, str) or type(source_method_index) is not int:
        raise AssertionError("validated name-pool method rows must have source identity")
    return {
        "method_id": method_id,
        "source_pair_id": source_pair_id,
        "source_method_index": source_method_index,
        "good_name": good_name,
        "semantic_mismatch_name": selected_name,
        "similarity": metadata["similarity"],
        "cutoff": metadata["cutoff"],
        "candidate_count": metadata["candidate_count"],
        "eligible_count": metadata["eligible_count"],
        "max_name_uses": usage_cap,
        "seed": config.seed,
        "bottom_fraction": config.bottom_fraction,
        "embedding_model": config.embedding_model,
        "dimension": dimension,
    }
