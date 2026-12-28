import math
from itertools import product

import numpy as np
from protocol import MODELS
from similarity import interval

CELLS = tuple(product(range(3), repeat=2))
SCOPES = (*MODELS, "overall", "shared_names")


def aggregate_block(pairs, multiplicities):
    n = len(pairs)
    if (
        not n
        or multiplicities.ndim != 2
        or multiplicities.shape[1] != n
        or not np.issubdtype(multiplicities.dtype, np.integer)
        or np.any(multiplicities < 0)
        or np.any(multiplicities.sum(axis=1) != n)
    ):
        raise ValueError(
            "invalid saved multiplicities: expected nonnegative integer draws of the original block size"
        )
    vectors = np.zeros((n, len(CELLS), 7), dtype=np.int64)
    features = np.zeros((n, len(CELLS), 3), dtype=float)
    for i, pair in enumerate(pairs):
        cell = pair["cell"]
        if not isinstance(cell, int) or cell not in range(len(CELLS)):
            raise ValueError(f"invalid frozen cell: {pair['pair_id']}: {cell}")
        for field in ("original", "aligned"):
            values = np.asarray(pair[field])
            if values.shape != (len(MODELS),) or not np.isin(values, (0, 1)).all():
                raise ValueError(f"invalid paired correctness: {pair['pair_id']}: {field}")
        original, aligned = pair["original_cosine"], pair["aligned_cosine"]
        if not all(math.isfinite(x) for x in (original, aligned)):
            raise ValueError(f"nonfinite name measurement: {pair['pair_id']}")
        vectors[i, cell] = [1, *pair["original"], *pair["aligned"]]
        features[i, cell] = [original, aligned, original - aligned]
    weights = np.vstack([np.ones(n, dtype=np.int64), multiplicities])
    counts = (weights @ vectors.reshape(n, -1)).reshape(len(weights), len(CELLS), 7)
    sums = (weights @ features.reshape(n, -1)).reshape(len(weights), len(CELLS), 3)
    if not np.isfinite(sums).all():
        raise ValueError("nonfinite aggregated feature sums")
    return counts, sums


def summarize_region(counts, sums):
    if counts.ndim != 2 or counts.shape[1] != 7 or sums.shape != (len(counts), 3) or len(counts) < 2:
        raise ValueError("invalid observed/replicate region axes")
    if (
        not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts < 0)
        or np.any(counts[:, 1:] > counts[:, :1])
        or not np.isfinite(sums).all()
    ):
        raise ValueError("invalid region counts or feature sums")
    n = counts[:, 0]
    differences = counts[:, 1:4] - counts[:, 4:7]
    recall = np.divide(
        differences * 100.0, n[:, None], out=np.full(differences.shape, np.nan), where=n[:, None] != 0
    )
    names = np.divide(sums[:, 2], n, out=np.full(len(n), np.nan), where=n != 0)
    values = np.column_stack([recall, recall.mean(axis=1), names])
    rows = []
    for i, scope in enumerate(SCOPES):
        estimate = float(values[0, i]) if n[0] else None
        rows.append(
            dict(
                scope=scope,
                metric="cosine_difference" if i == 4 else "recall_difference_pp",
                n=int(n[0]),
                **interval(estimate, values[1:, i]),
            )
        )
    return rows, values[1:]
