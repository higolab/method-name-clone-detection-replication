from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import random
from typing import Any, Mapping, Sequence

from lib.artifacts import sha256_json, sha256_text
from lib.code import parse_methods, rename_method
from lib.data import PromptRecord
from prompts.clone_detection.builder import (
    PROMPT_TEMPLATES,
    SYSTEM_PROMPT,
    TYPE4_DEFINITION,
    build_clone_detection_records,
)


NAME_ONLY = "name_only"
PAIR_LEVEL_SHUFFLED_GOOD_NAME = "pair_level_shuffled_good_name"
SIMILAR_BUT_WRONG_NAME = "similar_but_wrong_name"
EXPERIMENTS = (
    NAME_ONLY,
    PAIR_LEVEL_SHUFFLED_GOOD_NAME,
    SIMILAR_BUT_WRONG_NAME,
)
DEFAULT_SEED = 20260827
PROMPT_VARIANT = "type4_clone_definition_prompt"

NAME_ONLY_TEMPLATE = """You are given only the names of two methods.

""" + TYPE4_DEFINITION + """

Based only on these names, determine whether the two methods are
Type-4 code clones.

[Method name 1]
{method_name_1}

[Method name 2]
{method_name_2}"""


@dataclass(frozen=True)
class GoodNamePair:
    pair_id: str
    left: str
    right: str


def index_good_name_mapping(
    records: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, GoodNamePair]:
    expected = {_required_string(record, "pair_id") for record in records}
    if len(expected) != len(records):
        raise ValueError("Good-name records contain duplicate pair IDs")
    indexed: dict[str, GoodNamePair] = {}
    for row in rows:
        pair_id = _required_string(row, "source_id")
        if pair_id in indexed:
            raise ValueError(f"Good-name mapping contains duplicate pair ID: {pair_id}")
        renames = row.get("renames")
        if not isinstance(renames, list) or len(renames) != 2:
            raise ValueError(f"Good-name mapping must contain exactly two renames: {pair_id}")
        names: list[str] = []
        for index, rename in enumerate(renames):
            if not isinstance(rename, Mapping):
                raise ValueError(f"Good-name rename must be an object: {pair_id}/{index}")
            if rename.get("masked") != f"method_{index}":
                raise ValueError(f"Good-name mapping method order mismatch: {pair_id}/{index}")
            names.append(_required_string(rename, "good_name"))
        indexed[pair_id] = GoodNamePair(pair_id, names[0], names[1])
    missing = sorted(expected - indexed.keys())
    extra = sorted(indexed.keys() - expected)
    if missing:
        raise ValueError("Good-name mapping missing pair IDs: " + ", ".join(missing[:5]))
    if extra:
        raise ValueError("Good-name mapping has unknown pair IDs: " + ", ".join(extra[:5]))
    return indexed


def rename_target_with_donor(
    target: Mapping[str, Any], donor: GoodNamePair
) -> dict[str, Any]:
    language = _required_string(target, "language")
    methods = target.get("methods")
    if not isinstance(methods, list) or len(methods) != 2:
        raise ValueError("rename target must contain exactly two methods")
    renamed = copy.deepcopy(dict(target))
    output_methods = renamed["methods"]
    for index, replacement in enumerate((donor.left, donor.right)):
        method = methods[index]
        if not isinstance(method, Mapping) or method.get("index") != index:
            raise ValueError(f"rename target method index mismatch: {index}")
        parsed = parse_methods(language, _required_string(method, "code"))
        result = rename_method(parsed, replacement)
        output_methods[index]["name"] = replacement
        output_methods[index]["code"] = result.code
        output_methods[index]["code_hash"] = sha256_text(result.code)
    return renamed


def _rng(seed: int, experiment: str, dataset: str, language: str) -> random.Random:
    material = f"{seed}\0{experiment}\0{dataset}\0{language}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(material).digest(), "big"))


def assign_sattolo_donors(
    target_ids: Sequence[str], seed: int, dataset: str, language: str
) -> tuple[str, ...]:
    if len(target_ids) < 2:
        raise ValueError("Sattolo assignment requires at least two Clone pairs")
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("Sattolo assignment target IDs must be unique")
    donors = list(target_ids)
    generator = _rng(seed, PAIR_LEVEL_SHUFFLED_GOOD_NAME, dataset, language)
    for index in range(len(donors) - 1, 0, -1):
        selected = generator.randrange(index)
        donors[index], donors[selected] = donors[selected], donors[index]
    if any(target == donor for target, donor in zip(target_ids, donors, strict=True)):
        raise AssertionError("Sattolo assignment produced a fixed point")
    return tuple(donors)


def assign_clone_donors(
    target_ids: Sequence[str],
    donor_ids: Sequence[str],
    seed: int,
    dataset: str,
    language: str,
) -> tuple[str, ...]:
    if len(target_ids) != len(donor_ids):
        raise ValueError("similar-but-wrong assignment requires equal Clone and NonClone counts")
    if len(set(target_ids)) != len(target_ids) or len(set(donor_ids)) != len(donor_ids):
        raise ValueError("assignment pair IDs must be unique")
    donors = list(donor_ids)
    _rng(seed, SIMILAR_BUT_WRONG_NAME, dataset, language).shuffle(donors)
    return tuple(donors)


def build_name_only_prompt(
    record: Mapping[str, Any],
    names: GoodNamePair,
    manifest_hash: str,
    mapping_hash: str,
) -> PromptRecord:
    pair_id = _required_string(record, "pair_id")
    if names.pair_id != pair_id:
        raise ValueError("name-only mapping pair ID does not match target pair ID")
    prompt_input = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": NAME_ONLY_TEMPLATE.format(method_name_1=names.left, method_name_2=names.right)},
    ]
    return PromptRecord(
        id=_prompt_id(NAME_ONLY, pair_id),
        task="clone_detection",
        prompt_variant=PROMPT_VARIANT,
        input=prompt_input,
        metadata=_metadata(record, NAME_ONLY),
        provenance={
            "input_hash": sha256_json(prompt_input),
            "upstream_manifest_hash": manifest_hash,
            "mapping_artifact_hash": mapping_hash,
            "method_names": [names.left, names.right],
            "operation": "build_name_only_prompt",
            "validation": "passed",
        },
    )


def build_renamed_prompt(
    renamed: Mapping[str, Any],
    *,
    target: Mapping[str, Any],
    donor: GoodNamePair,
    experiment: str,
    seed: int,
    manifest_hash: str,
    mapping_hash: str,
) -> PromptRecord:
    if experiment not in {PAIR_LEVEL_SHUFFLED_GOOD_NAME, SIMILAR_BUT_WRONG_NAME}:
        raise ValueError(f"unsupported renamed experiment: {experiment}")
    required_label = "Clone" if experiment == PAIR_LEVEL_SHUFFLED_GOOD_NAME else "NonClone"
    if target.get("expected_label") != required_label:
        raise ValueError(f"{experiment} target must have expected label {required_label}")
    if renamed.get("pair_id") != target.get("pair_id"):
        raise ValueError("renamed record must preserve target pair ID")
    prepared = dict(renamed)
    prepared["condition"] = experiment
    prompt = build_clone_detection_records(prepared, manifest_hash)[0]
    return PromptRecord(
        id=_prompt_id(experiment, _required_string(target, "pair_id")),
        task=prompt.task,
        prompt_variant=prompt.prompt_variant,
        input=prompt.input,
        metadata=_metadata(target, experiment),
        provenance={
            **prompt.provenance,
            "mapping_artifact_hash": mapping_hash,
            "donor_pair_id": donor.pair_id,
            "donor_good_names": [donor.left, donor.right],
            "seed": seed,
            "assignment_algorithm": (
                "sattolo" if experiment == PAIR_LEVEL_SHUFFLED_GOOD_NAME
                else "seeded_clone_permutation"
            ),
            "operation": "rename_method",
            "validation": "passed",
        },
    )


def _metadata(record: Mapping[str, Any], condition: str) -> dict[str, str]:
    pair_id = _required_string(record, "pair_id")
    return {
        "id": pair_id,
        "pair_id": pair_id,
        "dataset": _required_string(record, "dataset"),
        "language": _required_string(record, "language"),
        "condition": condition,
        "expected_label": _required_string(record, "expected_label"),
    }


def _prompt_id(experiment: str, pair_id: str) -> str:
    stable = hashlib.sha256(f"{experiment}\0{pair_id}\0{PROMPT_VARIANT}".encode()).hexdigest()[:20]
    return f"additional-{experiment}-{stable}"


def _required_string(value: Mapping[str, Any], name: str) -> str:
    item = value.get(name)
    if not isinstance(item, str) or not item:
        raise ValueError(f"{name} must be a non-empty string")
    return item
