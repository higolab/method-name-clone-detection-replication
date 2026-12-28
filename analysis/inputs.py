"""Decode the frozen, one-row-per-model-and-pair decision matrix."""

import csv
import math

import pandas as pd
from controls import REQUIRED_CONDITIONS, Prediction
from performance import CONDITIONS, QuadPrediction, display_language
from protocol import KEYS, MODELS, STRATA
from similarity import join_clone_conditions

PROMPT = "type4_clone_definition_prompt"
CROSS = "pair_level_shuffled_good_name"
TRANSFER = "similar_but_wrong_name"
FIELDS = [
    *KEYS,
    "expected",
    *CONDITIONS,
    "name_only",
    CROSS,
    "cosine",
    "original_cosine",
    "tsed",
    "donor_pair_id",
    "assigned_cosine",
    TRANSFER,
]


def decode(row):
    key = tuple(row[k] for k in KEYS)
    model, dataset, language, pair = key
    if None in row or None in row.values() or model not in MODELS or (dataset, language) not in STRATA:
        raise ValueError(f"invalid row or undeclared stratum: {key}")
    positive = row["expected"] == "True"
    if not pair.startswith(f"{dataset}/{language}/{'Clone' if positive else 'NonClone'}"):
        raise ValueError(f"pair ID and gold label disagree: {key}")
    excluded = [TRANSFER] if positive else [CROSS, "assigned_cosine", "donor_pair_id"]
    if any(row[field] != "" for field in excluded):
        raise ValueError(f"unexpected out-of-scope value: {key}")
    for field in ["expected", *CONDITIONS, "name_only", CROSS if positive else TRANSFER]:
        if row[field] not in ("True", "False"):
            raise ValueError(f"invalid {field} for {key}: {row[field]!r}")
        row[field] = row[field] == "True"
    features = ["cosine", "original_cosine", "tsed"]
    if positive:
        features.append("assigned_cosine")
    for field in features:
        try:
            row[field] = float(row[field])
        except ValueError as cause:
            raise ValueError(f"invalid {field} for {key}") from cause
        if not math.isfinite(row[field]):
            raise ValueError(f"nonfinite {field} for {key}: {row[field]}")
    return key


def load(path):
    quads, addition, cross = [], [], []
    controls = {name: [] for name in sorted(REQUIRED_CONDITIONS)}
    seen, features = set(), {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"unexpected columns: {reader.fieldnames}")
        for row in reader:
            key = decode(row)
            if key in seen:
                raise ValueError(f"duplicate model-pair: {key}")
            seen.add(key)
            model, dataset, language, pair = key
            expected = row["expected"]
            shared = (
                expected,
                row["cosine"],
                row["original_cosine"],
                row["tsed"],
                row["donor_pair_id"],
            )
            if features.setdefault(pair, shared) != shared:
                raise ValueError(f"model-shared feature mismatch: {key}")
            quads.append(
                QuadPrediction(
                    model,
                    dataset,
                    display_language(language),
                    PROMPT,
                    pair,
                    expected,
                    {c: row[c] for c in CONDITIONS},
                )
            )
            for condition, records in controls.items():
                if row[condition] != "":
                    records.append(Prediction(*key, condition, expected, row[condition]))
            unit = dict(
                zip(KEYS, key, strict=True),
                expected=expected,
                tsed=row["tsed"],
                gold="Clone" if expected else "NonClone",
            )
            addition.append(
                dict(
                    unit,
                    cosine=row["cosine"],
                    original_cosine=row["original_cosine"],
                    original=row["original"],
                    mask=row["mask"],
                    aligned=row["good_name"],
                    name_only=row["name_only"],
                    cell=f"{dataset}/{language}",
                    mask_correct=row["mask"] == expected,
                    name_correct=row["name_only"] == expected,
                    changed=row["mask"] != row["good_name"],
                )
            )
            if expected:
                cross.append(
                    dict(
                        unit,
                        baseline=row["good_name"],
                        intervention=row[CROSS],
                        cosine=row["assigned_cosine"],
                        donor_pair_id=row["donor_pair_id"],
                    )
                )
    frame = pd.DataFrame.from_records(addition)
    joint, selection = join_clone_conditions(frame, pd.DataFrame.from_records(cross))
    return quads, controls, frame, joint, selection
