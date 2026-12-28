import math

import numpy as np
from protocol import MODELS
from similarity import interval

CONTRAST = "B_aligned_mask"


def summarize_region(counts, model_draws):
    if counts.ndim != 3 or counts.shape[1:] != (len(MODELS), 4):
        raise ValueError("region counts must be (observed plus draws, three models, four counts)")
    if model_draws.shape != (len(MODELS), len(counts) - 1):
        raise ValueError("model draw shape does not match saved replicate count")
    if not np.all(counts[:, :, 0] == counts[:, :1, 0]):
        raise ValueError("models do not share paired denominators")
    if np.any(counts < 0) or np.any(counts[:, :, 1:] > counts[:, :, :1]):
        raise ValueError("outcome count outside denominator")
    n = int(counts[0, 0, 0])
    mean = model_draws.mean(axis=0)
    estimate = math.fsum((int(c[2]) - int(c[1])) / n for c in counts[0]) / len(MODELS) if n else None
    recall = math.fsum(int(c[2]) / n for c in counts[0]) / len(MODELS) if n else None
    return dict(n=n, aligned_recall=recall, **interval(estimate, mean)), mean


def select_region_draws(saved, rows, counts, t, n):
    arrays = []
    for m, model in enumerate(MODELS):
        row = rows[(t, n, model)]
        c = counts[:, t, n, m]
        if (int(row["n"]), int(row["before"]), int(row["after"])) != tuple(c[0, :3]):
            raise ValueError(f"observed effect/count mismatch: {t}/{n}/{model}")
        draws = saved[row["draw_key"]]
        expected = np.divide(
            c[1:, 2] - c[1:, 1], c[1:, 0], out=np.full(len(c) - 1, np.nan), where=c[1:, 0] != 0
        )
        if not np.array_equal(draws, expected, equal_nan=True):
            raise ValueError(f"saved draws do not match paired counts: {row['draw_key']}")
        point = (int(c[0, 2]) - int(c[0, 1])) / int(c[0, 0]) if c[0, 0] else None
        if (point is None and row["estimate"] != "") or (
            point is not None and float(row["estimate"]) != point
        ):
            raise ValueError(f"point estimate/count mismatch: {row['draw_key']}")
        arrays.append(draws)
    return np.stack(arrays)
