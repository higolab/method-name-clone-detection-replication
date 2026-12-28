"""Apply the manuscript's reporting rules to the 36 pooled transition comparisons."""
from itertools import product

import numpy as np
from scipy.stats import binomtest

from bootstrap import holm_adjust
from protocol import MODELS, STRATA
from transitions import PLANNED_TESTS, SAMPLES

NONCOVERAGE = 0.01
THRESHOLD = 0.05
KEY = ("gold", "scope", "level", "transition")
GROUPS = ("incorrect", "correct")


def pooled_counts(identity, draws):
    """Reuse the same pair multiplicities and sorted model axis as transition_draws."""
    gold, scope, level, transition = identity
    models = sorted(MODELS)
    selected = [models.index(level)] if scope == "model" else list(range(len(models)))
    cells = [level] if scope == "dataset_language" else ["/".join(s) for s in STRATA]
    mask = int(transition == "worsening")
    counts = sum(draws[gold, cell][:, selected, mask].sum(axis=1) for cell in cells)
    if (counts.shape != (SAMPLES + 1, 2, 2) or np.any(counts < 0)
            or np.any(counts[:, :, 1] > counts[:, :, 0])):
        raise ValueError(f"invalid resampled counts for {identity}")
    return counts


def comparison(row, counts):
    """Keep descriptive counts even when the study withholds statistical inference."""
    key = tuple(row[k] for k in KEY)
    observed = counts[0]
    expected = [[row["eligible_" + g], row["events_" + g]] for g in GROUPS]
    invalid = int(np.count_nonzero(np.any(counts[1:, :, 0] == 0, axis=1)))
    if observed.tolist() != expected or invalid != row["invalid_draws"]:
        raise ValueError(f"observed counts or empty draws disagree for {key}")

    fields = (*KEY, "eligible_incorrect", "eligible_correct", "events_incorrect", "events_correct",
              "incorrect_rate", "correct_rate", "requested_draws", "invalid_draws")
    result = {k: row[k] for k in fields}
    result.update(status="unavailable", reason=None, estimate=None, ci_low=None, ci_high=None,
                  tail_count=None, raw_p=None, holm_p=None, mc_low=None, mc_high=None,
                  holm_upper=None, significant=None)
    missing = bool(np.any(observed[:, 0] == 0))
    if missing or invalid:
        if row["raw_p"] is not None:
            raise ValueError(f"unexpected p-value for empty group in {key}")
        result["reason"] = "empty_observed_group" if missing else "empty_group_in_bootstrap_draw"
        return result

    rates = counts[:, :, 1] / counts[:, :, 0]
    delta = rates[:, 1] - rates[:, 0]
    k = int(np.count_nonzero(np.abs(delta[1:] - delta[0]) >= abs(delta[0])))
    if row["estimate"] != delta[0] or row["raw_p"] != k / SAMPLES:
        raise ValueError(f"bootstrap estimate or tail count disagrees for {key}")
    if np.any((observed[:, 1] == 0) | (observed[:, 1] == observed[:, 0])):
        result.update(status="withheld", reason="observed_homogeneous_group")
        return result

    ci = binomtest(k, SAMPLES).proportion_ci(
        confidence_level=1 - NONCOVERAGE / PLANNED_TESTS, method="exact"
    )
    result.update(status="estimated", estimate=row["estimate"], ci_low=row["ci_low"],
                  ci_high=row["ci_high"], tail_count=k, raw_p=row["raw_p"],
                  mc_low=float(ci.low), mc_high=float(ci.high))
    return result


def manuscript_rows(rows, draws):
    scopes = [("overall", "all"), *(("model", m) for m in MODELS),
              *(("dataset_language", "/".join(s)) for s in STRATA)]
    expected = {(g, s, l, t) for g, (s, l), t in product(
        ("Clone", "NonClone"), scopes, ("improvement", "worsening"))}
    keys = [tuple(row[k] for k in KEY) for row in rows]
    if len(keys) != PLANNED_TESTS or set(keys) != expected:
        raise ValueError("missing, duplicate or unexpected transition comparison")
    output = [comparison(row, pooled_counts(key, draws)) for row, key in zip(rows, keys, strict=True)]
    # Keep all planned slots. The placeholder one never becomes a reported p-value.
    for source, target in (("raw_p", "holm_p"), ("mc_high", "holm_upper")):
        corrected = holm_adjust([r[source] if r["status"] == "estimated" else 1.0 for r in output])
        for row, value in zip(output, corrected, strict=True):
            if row["status"] == "estimated":
                row[target] = value
    for row in output:
        if row["status"] == "estimated":
            test = row["holm_upper"] if row["tail_count"] == 0 else row["holm_p"]
            row["significant"] = test < THRESHOLD
    return output
