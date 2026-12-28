"""Measure name similarity for independently generated names. Keep raw floating-point results."""
import csv
import json
import math
from pathlib import Path

import pandas as pd

from additional.original_name_similarity.records import load_original_name_pairs, build_original_name_pool
from rename.good_name.embedding_artifacts import read_complete_name_pool_input
from rename.good_name.embedding_validation import (
    EmbeddingResponse, EmbeddingResponseItem, validate_embedding_response,
)
from replay import EMBEDDING, GROUPS, OUTPUT, read_jsonl, requests, digest

CROSS = "pair_level_shuffled_good_name"


def cosine(left, right):
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    return numerator / (math.sqrt(sum(a*a for a in left)) * math.sqrt(sum(b*b for b in right)))


def aligned_study_value(raw):
    """Apply the archived Aligned metric only. Original uses the raw ratio."""
    if not math.isfinite(raw):
        raise ValueError(f"nonfinite Aligned cosine: {raw}")
    return max(-1.0, min(1.0, raw))


def unique(records, field):
    result = {}
    for record in records:
        key = record[field]
        if key in result:
            raise ValueError(f"duplicate {field}: {key}")
        result[key] = record
    return result


def original_vectors(batch, names):
    pending = unique(read_jsonl(batch / "input.jsonl"), "custom_id")
    errors = batch / "error.jsonl"
    if errors.exists() and errors.read_bytes():
        raise ValueError(f"embedding errors in {errors}")
    vectors = {}
    for response in read_jsonl(batch / "output.jsonl"):
        key = response["custom_id"]
        request = pending.pop(key)["body"]
        if response["error"] is not None or response["response"]["status_code"] != 200:
            raise ValueError(f"failed embedding batch: {key}")
        if request["model"] != EMBEDDING:
            raise ValueError(f"incorrect embedding model: {key}")
        body = response["response"]["body"]
        items = [EmbeddingResponseItem(item["index"], item["embedding"]) for item in body["data"]]
        embeddings, _ = validate_embedding_response(
            EmbeddingResponse(body["model"], items, None), request["input"], EMBEDDING, 3072)
        if vectors.keys() & embeddings.keys() or len(embeddings) != len(request["input"]):
            raise ValueError(f"duplicate original name: {key}")
        vectors.update(embeddings)
    if pending or vectors.keys() != set(names):
        raise ValueError(f"original name coverage mismatch, missing requests: {list(pending)}")
    return vectors


def original_cosines(batch):
    pairs, errors = load_original_name_pairs(OUTPUT / "dataset_variants/original/records.jsonl")
    if errors or len(pairs) != 10300:
        raise ValueError(f"invalid original population: {len(pairs)}, errors: {errors}")
    names = [r["name"] for r in build_original_name_pool(pairs)]
    vectors = original_vectors(batch, names)
    return {p.pair_id: cosine(vectors[p.name1].vector, vectors[p.name2].vector) for p in pairs}


def aligned_cosines(output, group):
    pool = read_complete_name_pool_input(output / "rename" / group / "name_pool",
                                         *group.split("/"), EMBEDDING)
    if pool.dimension != 3072:
        raise ValueError(f"invalid dimension: {group}")
    methods = unique(pool.method_rows, "method_id")
    records = unique(read_jsonl(output / "dataset_variants/good_name" / group / "records.jsonl"), "pair_id")
    assignments = unique(read_jsonl(output / "prompts/additional/name_only" / group / "assignments.jsonl"),
                         "target_pair_id")
    transfers = unique(read_jsonl(output / "prompts/additional" / CROSS / group / "assignments.jsonl"),
                       "target_pair_id")
    positives = {k for k, r in records.items() if r["expected_label"] == "Clone"}
    if assignments.keys() != records.keys() or transfers.keys() != positives:
        raise ValueError(f"misaligned assignment population: {group}")
    for pair, row in assignments.items():
        names = row["applied_good_names"]
        if names != row["target_original_names"] or row["validation"] != "passed":
            raise ValueError(f"unverified names: {pair}")
        measured = []
        for method in records[pair]["methods"]:
            key = f"{method['source_pair_id']}::{method['source_method_index']}"
            if methods[key]["good_name"] != method["name"]:
                raise ValueError(f"unaligned source method: {key}")
            measured.append(method["name"])
        if names != measured:
            raise ValueError(f"method names differ for {pair}")
        donor = ""
        if pair in positives:
            transfer = transfers[pair]
            donor = transfer["donor_pair_id"]
            if (donor not in positives or donor == pair or transfer["validation"] != "passed"
                    or transfer["applied_good_names"] != assignments[donor]["applied_good_names"]
                    or transfer["target_original_names"] != names):
                raise ValueError(f"donor mismatch: {pair}")
        left, right = (pool.embeddings[n].vector for n in names)
        yield pair, cosine(left, right), donor


def import_measurements(path, metrics):
    """Replay the study's CSV import for Aligned and TSED, preserving the inputs."""
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pair_id", "tsed", "aligned_raw", "aligned_archived"])
        for pair, row in metrics.items():
            raw = row["aligned_raw"]
            writer.writerow([pair, row["tsed"], raw, aligned_study_value(raw)])
    imported = pd.read_csv(path, keep_default_na=False).set_index("pair_id")
    if not imported.index.is_unique or set(imported.index) != metrics.keys():
        raise ValueError("measurement import changed pair identities")
    for pair, row in metrics.items():
        row["cosine"] = float(imported.at[pair, "aligned_archived"])
        row["tsed"] = float(imported.at[pair, "tsed"])
    for row in metrics.values():
        donor = row["donor_pair_id"]
        row["assigned_cosine"] = metrics[donor]["cosine"] if donor else ""


def measure(directory):
    if (directory / "features.json").exists():
        raise FileExistsError(directory / "features.json")
    original = original_cosines(directory / "original_names/batch")
    with (directory / "tsed/pair_features.csv").open() as stream:
        features = unique(csv.DictReader(stream), "pair_id")
    if features.keys() != original.keys() or (directory / "tsed/errors.jsonl").read_bytes():
        raise ValueError("TSED measurement population mismatch")
    metrics = {}
    hashes = {}
    for group in GROUPS:
        for condition in ("name_only", CROSS):
            path = f"additional/{condition}/{group}"
            hashes[path] = digest(requests(OUTPUT, path))
        for pair, value, donor in aligned_cosines(OUTPUT, group):
            if pair not in original:
                raise ValueError(f"duplicate or unexpected Aligned pair: {pair}")
            metrics[pair] = dict(aligned_raw=value, original_cosine=original.pop(pair),
                                 tsed=features.pop(pair)["tsed"], donor_pair_id=donor)
    if features or original:
        raise ValueError(f"unmatched pairs: {sorted(original)}")
    import_measurements(directory / "measurements.csv", metrics)
    with (directory / "features.json").open("x") as stream:
        json.dump({"hashes": hashes, "pairs": metrics}, stream, allow_nan=False)


def apply_features(rows, path):
    measured = json.loads(path.read_text())
    pairs = measured["pairs"]
    if pairs.keys() != {pair for model, pair in rows}:
        raise ValueError("feature population mismatch")
    for group in GROUPS:
        for condition in ("name_only", CROSS):
            relative = f"additional/{condition}/{group}"
            if digest(requests(OUTPUT, relative)) != measured["hashes"][relative]:
                raise ValueError(f"features from a different run: {relative}")
    for (_, pair), row in rows.items():
        for field in ("cosine", "original_cosine", "tsed", "donor_pair_id", "assigned_cosine"):
            row[field] = pairs[pair][field]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    measure(parser.parse_args().directory)
