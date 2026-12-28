from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import hashlib
import heapq
from pathlib import Path
import random
import re
from typing import Any

from lib.artifacts import AtomicDirectory, StepManifest, sha256_file, sha256_text
from lib.code import (
    CodeOperationError,
    IdentifierKind,
    extract_method_pair,
    mask_identifiers,
    parse_methods,
    parse_source,
    remove_comments,
)
from lib.code.languages import language_spec
from lib.data import (
    ORIGINAL_SOURCE_ERROR_OPERATIONS,
    MethodCodeRecord,
    MethodPairRecord,
    SourceFileRef,
    SourceQuery,
    discover_source_files,
    read_source,
    write_jsonl,
)


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "schemas" / "method-pair-record-v1.json"
)
DEFAULT_NONCLONE_SEED = 20260812
SCB_QUESTION_PATTERN = re.compile(
    r"^\s*(?:/\*+|\*+)?\s*stack\s+overflow\s+question\s*#\s*:\s*"
    r"(\d+)\s*(?:\*/)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


class ParseContext(str, Enum):
    COMPILATION_UNIT = "compilation_unit"
    CLASS_MEMBER_FRAGMENT = "class_member_fragment"


class SourceMetadataPolicy(str, Enum):
    NONE = "none"
    SCB_STACKOVERFLOW_HEADER = "scb_stackoverflow_header"


@dataclass(frozen=True)
class SourceSet:
    dataset: str
    language: str
    root: Path
    parse_context: ParseContext
    include_extensionless: bool = False
    metadata_policy: SourceMetadataPolicy = SourceMetadataPolicy.NONE


@dataclass(frozen=True)
class OriginalVariantResult:
    clone_count: int
    nonclone_count: int
    error_count: int
    output_dir: Path


@dataclass(frozen=True)
class _MethodCandidate:
    source: MethodPairRecord
    method: MethodCodeRecord
    question_id: str | None

    @property
    def identity(self) -> tuple[str, int]:
        return (self.method.source_pair_id, self.method.source_method_index)


@dataclass(frozen=True)
class NonCloneGroupResult:
    records: tuple[MethodPairRecord, ...]
    group_seed: int
    matching_steps: int


def build_original_variant(
    source_sets: tuple[SourceSet, ...],
    output_dir: Path,
    *,
    seed: int = DEFAULT_NONCLONE_SEED,
    replace: bool = False,
) -> OriginalVariantResult:
    accepted: dict[tuple[str, str, str], MethodPairRecord] = {}
    source_candidates: dict[
        tuple[str, str, str],
        list[tuple[SourceFileRef, ParseContext, SourceMetadataPolicy]]
    ] = {}
    errors: list[dict[str, Any]] = []
    inputs: dict[str, str] = {}
    input_hashes: dict[str, str] = {}
    strategies: Counter[str] = Counter()
    matching_groups: dict[str, dict[str, int]] = {}

    for source_set in source_sets:
        spec = language_spec(source_set.language)
        refs = discover_source_files(
            SourceQuery(
                source_set.root,
                spec.extensions,
                source_set.include_extensionless,
                language=spec.name,
                stem_prefix="Clone",
            )
        )
        for ref in refs:
            source_id = ref.relative_path.with_suffix("").as_posix()
            key = (source_set.dataset, spec.name, source_id)
            source_candidates.setdefault(key, []).append(
                (ref, source_set.parse_context, source_set.metadata_policy)
            )

    for key, candidates in sorted(source_candidates.items()):
        dataset, language, source_id = key
        qualified_source_id = f"{dataset}/{language}/{source_id}"
        if len(candidates) != 1:
            errors.append(
                {
                    "schema_version": "1.0",
                    "source_id": qualified_source_id,
                    "dataset": dataset,
                    "language": language,
                    "input_paths": [str(item[0].path) for item in candidates],
                    "parse_contexts": [item[1].value for item in candidates],
                    "metadata_policies": [item[2].value for item in candidates],
                    "operation": "resolve_original_source",
                    "error_category": "source_cardinality_error",
                    "error_type": "ValueError",
                    "error": f"expected exactly one source; found {len(candidates)}",
                }
            )
            continue
        ref, parse_context, metadata_policy = candidates[0]
        input_key = f"raw/{qualified_source_id}{ref.path.suffix}"
        try:
            input_hashes[input_key] = sha256_file(ref.path)
            document = read_source(ref)
            inputs[input_key] = document.text
        except (OSError, UnicodeError) as exc:
            errors.append(
                {
                    "schema_version": "1.0",
                    "source_id": qualified_source_id,
                    "dataset": dataset,
                    "language": language,
                    "input_path": str(ref.path),
                    "parse_context": parse_context.value,
                    "operation": "read_original_source",
                    "error_category": "source_read_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue
        try:
            question_id = _source_question_id(document.text, metadata_policy)
        except ValueError as exc:
            errors.append(
                {
                    "schema_version": "1.0",
                    "source_id": qualified_source_id,
                    "dataset": dataset,
                    "language": language,
                    "input_path": str(ref.path),
                    "parse_context": parse_context.value,
                    "operation": "extract_source_metadata",
                    "metadata_policy": metadata_policy.value,
                    "error_category": "source_metadata_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue
        try:
            if parse_context is ParseContext.COMPILATION_UNIT:
                parse_input = parse_source
            elif parse_context is ParseContext.CLASS_MEMBER_FRAGMENT:
                parse_input = parse_methods
            else:
                raise ValueError(f"unsupported parse context: {parse_context!r}")
            parsed = parse_input(language, document.text, "rewrite")
            extract_method_pair(parsed)
            normalized = remove_comments(parsed)
            normalized_parsed = parse_input(language, normalized.code, "rewrite")
            pair = extract_method_pair(normalized_parsed)
            preflight = mask_identifiers(
                normalized_parsed,
                frozenset({IdentifierKind.METHOD}),
            )
            preflight_pair = extract_method_pair(
                parse_input(language, preflight.code, "rewrite")
            )
            masked_names = [method.name for method in preflight_pair.methods]
            if masked_names != ["method_0", "method_1"]:
                raise ValueError(
                    "method mask preflight produced unexpected names: "
                    f"{masked_names!r}"
                )
            record = _clone_record(
                dataset,
                language,
                source_id,
                ref.path,
                document.sha256,
                normalized.after_hash,
                preflight.after_hash,
                pair,
                parse_context,
                metadata_policy,
                question_id,
            )
            accepted[key] = record
            strategies[pair.parse_strategy] += 1
        except Exception as exc:
            errors.append(
                {
                    "schema_version": "1.0",
                    "source_id": qualified_source_id,
                    "dataset": dataset,
                    "language": language,
                    "input_path": str(ref.path),
                    "parse_context": parse_context.value,
                    "operation": "build_original_method_pair",
                    "error_category": _code_error_category(exc),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    source_groups = {(item.dataset, language_spec(item.language).name) for item in source_sets}
    clone_records: list[MethodPairRecord] = []
    nonclone_records: list[MethodPairRecord] = []
    for group in sorted(source_groups):
        group_clones = sorted(
            (
                record
                for (dataset, language, _), record in accepted.items()
                if (dataset, language) == group
            ),
            key=lambda record: record.pair_id,
        )
        group_parse_contexts = sorted(
            {
                item.parse_context.value
                for item in source_sets
                if (item.dataset, language_spec(item.language).name) == group
            }
        )
        if len(group_clones) < 2:
            errors.append(
                {
                    "schema_version": "1.0",
                    "source_id": f"{group[0]}/{group[1]}",
                    "dataset": group[0],
                    "language": group[1],
                    "operation": "build_constrained_nonclone_pairs",
                    "parse_contexts": group_parse_contexts,
                    "error_category": "group_cardinality_error",
                    "error_type": "ValueError",
                    "error": "requires at least two eligible Clone pairs; "
                    f"found {len(group_clones)}",
                }
            )
            clone_records.extend(group_clones)
            continue
        clone_records.extend(group_clones)
        try:
            matched = _constrained_nonclones(group, group_clones, seed)
        except ValueError as exc:
            errors.append(
                {
                    "schema_version": "1.0",
                    "source_id": f"{group[0]}/{group[1]}",
                    "dataset": group[0],
                    "language": group[1],
                    "operation": "build_constrained_nonclone_pairs",
                    "parse_contexts": group_parse_contexts,
                    "error_category": "nonclone_matching_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue
        nonclone_records.extend(matched.records)
        matching_groups[f"{group[0]}/{group[1]}"] = {
            "group_seed": matched.group_seed,
            "matching_steps": matched.matching_steps,
            "candidate_method_count": len(group_clones) * 2,
            "nonclone_count": len(matched.records),
        }

    records = sorted(
        [*clone_records, *nonclone_records],
        key=lambda item: item.record_id,
    )
    errors.sort(key=lambda item: item["source_id"])
    with AtomicDirectory(output_dir, replace=replace) as staging:
        records_path = staging / "records.jsonl"
        errors_path = staging / "errors.jsonl"
        write_jsonl(
            records_path,
            (record.to_dict() for record in records),
            SCHEMA_PATH,
        )
        write_jsonl(errors_path, errors)
        records_text = records_path.read_text(encoding="utf-8")
        errors_text = errors_path.read_text(encoding="utf-8")
        manifest = StepManifest.create(
            step="dataset_variant_original",
            configuration={
                "condition": "original",
                "source_sets": [
                    {
                        "dataset": item.dataset,
                        "language": language_spec(item.language).name,
                        "root": str(item.root.resolve()),
                        "include_extensionless": item.include_extensionless,
                        "parse_context": item.parse_context.value,
                        "metadata_policy": item.metadata_policy.value,
                    }
                    for item in source_sets
                ],
                "mask_preflight": "mask",
                "nonclone_generation": {
                    "policy": "seeded_conflict_bucket_matching",
                    "seed": seed,
                    "candidate_use_count": 1,
                    "forbidden_pairs": [
                        "same_source_pair_id",
                        "same_stackoverflow_question_id_when_present",
                    ],
                    "groups": matching_groups,
                },
            },
            inputs=inputs,
            input_hashes=input_hashes,
            outputs={
                "records.jsonl": records_text,
                "errors.jsonl": errors_text,
            },
            counts={
                "success": len(records),
                "skip": 0,
                "error": len(errors),
            },
            strategies=strategies,
            status=(
                "complete"
                if all(
                    error.get("operation") in ORIGINAL_SOURCE_ERROR_OPERATIONS
                    for error in errors
                )
                else "failed"
            ),
        )
        manifest.write(staging / "manifest.json")

    return OriginalVariantResult(
        len(clone_records),
        len(nonclone_records),
        len(errors),
        output_dir,
    )


def _clone_record(
    dataset: str,
    language: str,
    source_id: str,
    input_path: Path,
    raw_hash: str,
    canonical_hash: str,
    preflight_hash: str,
    pair: Any,
    parse_context: ParseContext,
    metadata_policy: SourceMetadataPolicy,
    question_id: str | None,
) -> MethodPairRecord:
    pair_id = f"{dataset}/{language}/{source_id}"
    methods = tuple(
        _method_record(method.index, method.name, method.code, pair_id, method.index)
        for method in pair.methods
    )
    return MethodPairRecord(
        record_id=f"{dataset}/{language}/original/{source_id}",
        pair_id=pair_id,
        dataset=dataset,
        language=language,
        condition="original",
        expected_label="Clone",
        methods=methods,
        transformation={
            "kind": "canonical",
            "comments_removed": True,
            "mask_preflight": "mask",
        },
        provenance={
            "input_path": str(input_path),
            "raw_source_hash": raw_hash,
            "canonical_source_hash": canonical_hash,
            "mask_preflight_hash": preflight_hash,
            "parse_strategy": pair.parse_strategy,
            "parse_context": parse_context.value,
            "source_metadata_policy": metadata_policy.value,
            "stackoverflow_question_id": question_id,
        },
    )


def _constrained_nonclones(
    group: tuple[str, str],
    clones: list[MethodPairRecord],
    seed: int,
) -> NonCloneGroupResult:
    candidates = tuple(
        _MethodCandidate(
            source=clone,
            method=method,
            question_id=_clone_question_id(clone),
        )
        for clone in clones
        for method in clone.methods
    )
    candidates = tuple(sorted(candidates, key=lambda item: item.identity))
    group_seed = _group_seed(seed, group)
    rng = random.Random(group_seed)
    buckets: dict[tuple[str, str], list[_MethodCandidate]] = {}
    for candidate in candidates:
        key = _candidate_conflict_group(candidate)
        buckets.setdefault(key, []).append(candidate)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    largest = max((len(bucket) for bucket in buckets.values()), default=0)
    if largest > len(candidates) // 2:
        raise ValueError(
            f"{group[0]}/{group[1]} could not generate a constrained "
            "NonClone matching: largest conflict group exceeds half "
            f"of the {len(candidates)} candidates"
        )

    heap: list[
        tuple[int, float, tuple[str, str], list[_MethodCandidate]]
    ] = []
    for key, bucket in sorted(buckets.items()):
        heapq.heappush(heap, (-len(bucket), rng.random(), key, bucket))

    accepted: list[_MethodCandidate] = []
    while heap:
        if len(heap) < 2:
            raise ValueError(
                f"{group[0]}/{group[1]} could not generate a constrained "
                "NonClone matching: one conflict group remains"
            )
        left_entry = heapq.heappop(heap)
        right_entry = heapq.heappop(heap)
        left_bucket = left_entry[3]
        right_bucket = right_entry[3]
        left = left_bucket.pop()
        right = right_bucket.pop()
        if rng.getrandbits(1):
            left, right = right, left
        accepted.extend((left, right))
        if left_bucket:
            heapq.heappush(
                heap,
                (-len(left_bucket), rng.random(), left_entry[2], left_bucket),
            )
        if right_bucket:
            heapq.heappush(
                heap,
                (-len(right_bucket), rng.random(), right_entry[2], right_bucket),
            )

    matching_steps = len(accepted) // 2
    records = tuple(
        _nonclone_record(
            group,
            index // 2,
            accepted[index],
            accepted[index + 1],
            seed,
            group_seed,
            index // 2 + 1,
        )
        for index in range(0, len(accepted), 2)
    )
    _validate_nonclone_matching(candidates, records)
    return NonCloneGroupResult(records, group_seed, matching_steps)


def _candidate_conflict_group(
    candidate: _MethodCandidate,
) -> tuple[str, str]:
    if candidate.question_id is not None:
        return ("stackoverflow_question", candidate.question_id)
    return ("source_pair", candidate.method.source_pair_id)


def _clone_question_id(clone: MethodPairRecord) -> str | None:
    value = clone.provenance["stackoverflow_question_id"]
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(
            f"invalid Stack Overflow question ID: {clone.pair_id}: {value!r}"
        )
    return value


def _nonclone_record(
    group: tuple[str, str],
    index: int,
    left: _MethodCandidate,
    right: _MethodCandidate,
    seed: int,
    group_seed: int,
    matching_step: int,
) -> MethodPairRecord:
    pair_id = f"{group[0]}/{group[1]}/NonClone{index}"
    return MethodPairRecord(
        record_id=f"{group[0]}/{group[1]}/original/NonClone{index}",
        pair_id=pair_id,
        dataset=group[0],
        language=group[1],
        condition="original",
        expected_label="NonClone",
        methods=(
            _method_record(
                0,
                left.method.name,
                left.method.code,
                left.method.source_pair_id,
                left.method.source_method_index,
            ),
            _method_record(
                1,
                right.method.name,
                right.method.code,
                right.method.source_pair_id,
                right.method.source_method_index,
            ),
        ),
        transformation={
            "kind": "canonical_nonclone_composition",
            "comments_removed": True,
        },
        provenance={
            "generated": True,
            "generation_policy": "seeded_conflict_bucket_matching",
            "seed": seed,
            "group_seed": group_seed,
            "matching_step": matching_step,
            "left_source_pair_id": left.method.source_pair_id,
            "left_source_method_index": left.method.source_method_index,
            "left_source_question_id": left.question_id,
            "left_parse_context": left.source.provenance["parse_context"],
            "right_source_pair_id": right.method.source_pair_id,
            "right_source_method_index": right.method.source_method_index,
            "right_source_question_id": right.question_id,
            "right_parse_context": right.source.provenance["parse_context"],
            "validation": "complete_method_coverage_and_forbidden_pairs",
        },
    )


def _validate_nonclone_matching(
    candidates: tuple[_MethodCandidate, ...],
    records: tuple[MethodPairRecord, ...],
) -> None:
    expected = Counter(candidate.identity for candidate in candidates)
    actual = Counter(
        (method.source_pair_id, method.source_method_index)
        for record in records
        for method in record.methods
    )
    if actual != expected:
        raise ValueError(
            "generated NonClone methods do not exactly cover the candidate population"
        )
    if len(records) * 2 != len(candidates):
        raise ValueError(
            "generated NonClone count does not match the candidate population"
        )
    questions = {
        candidate.identity: candidate.question_id
        for candidate in candidates
    }
    for record in records:
        left, right = record.methods
        if left.source_pair_id == right.source_pair_id:
            raise ValueError(
                f"generated same-source NonClone pair: {record.pair_id}"
            )
        left_question = questions[(left.source_pair_id, left.source_method_index)]
        right_question = questions[(right.source_pair_id, right.source_method_index)]
        if (
            left_question is not None
            and right_question is not None
            and left_question == right_question
        ):
            raise ValueError(
                f"generated same-question NonClone pair: "
                f"{record.pair_id}: {left_question}"
            )


def _group_seed(seed: int, group: tuple[str, str]) -> int:
    digest = hashlib.sha256(
        f"{seed}\0{group[0]}\0{group[1]}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _source_question_id(
    source: str,
    policy: SourceMetadataPolicy,
) -> str | None:
    if policy is SourceMetadataPolicy.NONE:
        return None
    if policy is not SourceMetadataPolicy.SCB_STACKOVERFLOW_HEADER:
        raise ValueError(f"unsupported source metadata policy: {policy!r}")
    matches = SCB_QUESTION_PATTERN.findall(source)
    if len(matches) != 1:
        raise ValueError(
            "expected exactly one Stack Overflow question ID; "
            f"found {len(matches)}"
        )
    return matches[0]


def _code_error_category(exc: Exception) -> str:
    if isinstance(exc, CodeOperationError):
        return exc.error_category
    return "source_transformation_error"


def _method_record(
    index: int,
    name: str,
    code: str,
    source_pair_id: str,
    source_method_index: int,
) -> MethodCodeRecord:
    return MethodCodeRecord(
        index=index,
        name=name,
        code=code,
        code_hash=sha256_text(code),
        source_pair_id=source_pair_id,
        source_method_index=source_method_index,
    )
