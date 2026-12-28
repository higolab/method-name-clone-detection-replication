from itertools import combinations

import numpy as np
import pandas as pd
from protocol import KEYS, MODELS, PAIR, SIZES, STRATA

SAMPLES = 10_000
SEED = 20260913
CONDITIONS = ("mask", "aligned", "reassigned")
CONTRASTS = (
    ("B_aligned_mask", "aligned", "mask"),
    ("C_reassigned_mask", "reassigned", "mask"),
    ("C_reassigned_aligned", "reassigned", "aligned"),
)
FEATURES = ("tsed", "target_cosine")


def validate_units(frame, outcomes, features, classes):
    fields = KEYS + ["gold", "expected", *outcomes, *features]
    missing = sorted(set(fields) - set(frame))
    if missing:
        raise ValueError(f"missing population fields: {missing}")
    bad = frame[fields].isna().any(axis=1) | frame.duplicated(KEYS, keep=False)
    for field in KEYS + ["gold"]:
        bad |= ~frame[field].map(lambda value: isinstance(value, str) and bool(value))
    if bad.any():
        raise ValueError(f"invalid or duplicate identities: {frame.loc[bad, KEYS].to_dict('records')}")
    for field in ["expected", *outcomes]:
        if not pd.api.types.is_bool_dtype(frame[field]):
            raise ValueError(f"nonboolean {field}: {frame[KEYS + [field]].to_dict('records')}")
    bad = ~frame.gold.isin(classes) | ~frame.expected.eq(frame.gold.eq("Clone"))
    if bad.any():
        raise ValueError(
            f"class and expected disagree: {frame.loc[bad, KEYS + ['gold', 'expected']].to_dict('records')}"
        )
    for feature in features:
        low, high = (0, 1) if feature == "tsed" else (-1, 1)
        bad = ~np.isfinite(frame[feature]) | ~frame[feature].between(low, high)
        if bad.any():
            raise ValueError(
                f"invalid {feature}: {frame.loc[bad, KEYS + [feature]].to_dict('records')}"
            )
    inconsistent = frame.groupby(PAIR)[["gold", *features]].nunique().ne(1).any(axis=1)
    incomplete = frame.groupby(PAIR).size().ne(len(MODELS))
    if inconsistent.any() or incomplete.any():
        present = set(frame[KEYS].itertuples(index=False, name=None))
        missing = [
            dict(zip(KEYS, (model, *pair), strict=True))
            for pair in incomplete[incomplete].index
            for model in MODELS
            if (model, *pair) not in present
        ]
        raise ValueError(
            f"inconsistent/missing model counterparts: {inconsistent.index[inconsistent | incomplete].tolist()}; missing={missing}"
        )


def validate_population_grid(frame, classes, sizes):
    expected = {
        (g, m, d, l): n
        for g in classes
        for m in MODELS
        for (d, l), n in zip(STRATA, sizes, strict=True)
    }
    actual = frame.groupby(["gold", *KEYS[:3]]).size().to_dict()
    if actual != expected:
        raise ValueError(f"incomplete population grid: {actual}; expected={expected}")


def join_clone_conditions(addition, cross, sizes=SIZES):
    validate_units(
        addition, ("mask", "aligned", "name_only"), ("cosine", "tsed"), ("Clone", "NonClone")
    )
    validate_units(cross, ("baseline", "intervention"), ("cosine", "tsed"), ("Clone",))
    selection = addition[KEYS + ["gold"]].copy()
    selection["disposition"] = np.where(addition.gold.eq("Clone"), "included", "nonclone_out_of_scope")
    targets = addition.loc[
        addition.gold.eq("Clone"),
        KEYS + ["gold", "expected", "mask", "aligned", "cosine", "tsed", "original", "original_cosine"],
    ].rename(columns={"cosine": "target_cosine"})
    assigned = cross[KEYS + ["baseline", "intervention", "cosine", "tsed", "donor_pair_id"]].rename(
        columns={"intervention": "reassigned", "cosine": "assigned_cosine", "tsed": "receiving_tsed"}
    )
    joined = targets.merge(assigned, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    bad = (
        joined._merge.ne("both")
        | joined.aligned.ne(joined.baseline)
        | joined.tsed.ne(joined.receiving_tsed)
    )
    if bad.any():
        raise ValueError(
            f"condition counterpart/reference mismatch: {joined.loc[bad, KEYS].to_dict('records')}"
        )
    validate_population_grid(addition, ("Clone", "NonClone"), sizes)
    validate_population_grid(cross, ("Clone",), sizes)
    bad = ~joined.donor_pair_id.map(lambda x: isinstance(x, str) and bool(x))
    bad |= joined.pair_id.eq(joined.donor_pair_id)
    if bad.any():
        raise ValueError(f"invalid/self donor: {joined.loc[bad, KEYS].to_dict('records')}")
    donor_pairs = targets.loc[targets.model.eq(MODELS[0]), PAIR + ["target_cosine"]].rename(
        columns={"pair_id": "donor_pair_id", "target_cosine": "donor_cosine"}
    )
    joined = joined.drop(columns="_merge").merge(
        donor_pairs,
        on=["dataset", "language", "donor_pair_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    bad = joined._merge.ne("both") | joined.assigned_cosine.ne(joined.donor_cosine)
    if bad.any():
        raise ValueError(
            f"donor identity/feature mismatch: {joined.loc[bad, KEYS + ['donor_pair_id']].to_dict('records')}"
        )
    bad_pairs = joined.groupby(PAIR).donor_pair_id.transform("nunique").ne(1)
    donor_duplicates = joined.duplicated(["model", "dataset", "language", "donor_pair_id"], keep=False)
    if bad_pairs.any() or donor_duplicates.any():
        invalid = joined.loc[bad_pairs | donor_duplicates, KEYS + ["donor_pair_id"]]
        raise ValueError(
            f"donor assignment not identical across models or not one-to-one: {invalid.to_dict('records')}"
        )
    return joined.drop(columns=["_merge", "baseline", "receiving_tsed", "donor_cosine"]).sort_values(
        KEYS
    ), selection


def define_axis(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("bin population must be nonempty and finite")
    edges, decisions = [], []
    for q, value in zip(
        (1 / 3, 2 / 3), np.quantile(values, [1 / 3, 2 / 3], method="linear"), strict=True
    ):
        reason = "maximum" if value == values.max() else "duplicate" if value in edges else "retained"
        decisions.append({"quantile": q, "value": float(value), "decision": reason})
        if reason == "retained":
            edges.append(float(value))
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "edges": edges,
        "quantiles": decisions,
    }


def assign_axis(values, axis):
    values = np.asarray(values)
    if (
        not np.isfinite(values).all()
        or (values < axis["minimum"]).any()
        or (values > axis["maximum"]).any()
    ):
        raise ValueError("value outside declared feature range")
    return np.searchsorted(axis["edges"], values, side="left")


def build_grid(frame):
    reference = frame.loc[frame.model.eq(MODELS[0])].sort_values(PAIR)
    axes = {f: define_axis(reference[f]) for f in FEATURES}
    result = frame.copy()
    for feature in FEATURES:
        result[feature + "_bin"] = assign_axis(result[feature], axes[feature])
    return result, axes


def interval(estimate, draws):
    valid = np.isfinite(draws)
    row = {
        "estimate": estimate,
        "ci_low": None,
        "ci_high": None,
        "valid_draws": int(valid.sum()),
        "invalid_draws": int((~valid).sum()),
    }
    if estimate is None:
        return row | {"ci_status": "empty_observed_bin"}
    if not valid.all():
        return row | {"ci_status": "empty_bootstrap_bin"}
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    status = (
        "no_bootstrap_variation"
        if np.all(draws == draws[0])
        else "zero_width_percentile"
        if low == high
        else "available"
    )
    return row | {"ci_low": float(low), "ci_high": float(high), "ci_status": status}


def count_and_resample(frame, shape, samples, seed, output):
    shape_counts = (samples + 1, *shape, len(MODELS), 4)
    counts = np.zeros(shape_counts, dtype=np.int64)
    blocks = []
    for index, (dataset, language) in enumerate(STRATA):
        part = frame.loc[frame.dataset.eq(dataset) & frame.language.eq(language)].sort_values(
            ["pair_id", "model"]
        )
        ids = sorted(part.pair_id.unique())
        if not ids:
            raise ValueError(f"empty bootstrap input: {dataset}/{language}")
        weights = np.random.Generator(np.random.PCG64(seed + index)).multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=samples
        )
        all_weights = np.vstack([np.ones(len(ids), dtype=np.int64), weights])
        vectors = np.zeros((len(ids), *shape, len(MODELS), 4), dtype=np.int64)
        for m, model in enumerate(MODELS):
            model_rows = part.loc[part.model.eq(model)].set_index("pair_id").loc[ids]
            if len(model_rows) != len(ids):
                raise ValueError(f"incomplete resampling block: {dataset}/{language}/{model}")
            for i, row in enumerate(model_rows.to_dict("records")):
                vectors[i, row["tsed_bin"], row["target_cosine_bin"], m] = [
                    1,
                    *[int(row[c]) for c in CONDITIONS],
                ]
        counts += (all_weights @ vectors.reshape(len(ids), -1)).reshape(shape_counts)
        filename = f"pair_draws_{index}.npz"
        np.savez_compressed(output / filename, multiplicities=weights, pair_ids=np.asarray(ids))
        blocks.append(
            {
                "dataset": dataset,
                "language": language,
                "seed": seed + index,
                "pairs": len(ids),
                "file": filename,
            }
        )
    if not np.all(counts[..., 0] == counts[..., :1, 0]) or np.any(counts[..., 1:] > counts[..., :1]):
        raise ValueError("paired denominator/count invariant failed")
    return counts, blocks


def summarize(frame, counts, shape):
    rates, effects, model_differences, composition, issues = [], [], [], [], []
    draws_saved = {}
    condition_index = {c: i + 1 for i, c in enumerate(CONDITIONS)}
    for t in range(shape[0]):
        for n in range(shape[1]):
            cell = frame.loc[frame.tsed_bin.eq(t) & frame.target_cosine_bin.eq(n)]
            for m, model in enumerate(MODELS):
                part = cell.loc[cell.model.eq(model)]
                count = counts[:, t, n, m]
                identity = {"tsed_bin": t, "name_bin": n, "model": model, "n": len(part)}
                if count[0, 0] != len(part):
                    raise ValueError(f"count mismatch: {identity}")
                rates.append(
                    identity
                    | {c + "_positive": int(part[c].sum()) for c in CONDITIONS}
                    | {c + "_recall": float(part[c].mean()) if len(part) else None for c in CONDITIONS}
                )
                for dataset, language in STRATA:
                    sub = part.loc[part.dataset.eq(dataset) & part.language.eq(language)]
                    composition.append(
                        identity
                        | {"dataset": dataset, "language": language, "n": len(sub)}
                        | {c + "_positive": int(sub[c].sum()) for c in CONDITIONS}
                        | {
                            key: float((sub[after].astype(int) - sub[before].astype(int)).mean())
                            if len(sub)
                            else None
                            for key, after, before in CONTRASTS
                        }
                    )
                for contrast, after, before in CONTRASTS:
                    numerator = count[:, condition_index[after]] - count[:, condition_index[before]]
                    draws = np.divide(
                        numerator[1:],
                        count[1:, 0],
                        out=np.full(len(count) - 1, np.nan),
                        where=count[1:, 0] != 0,
                    )
                    estimate = float(numerator[0] / len(part)) if len(part) else None
                    key = f"{contrast}_{t}_{n}_{m}"
                    draws_saved[key] = draws
                    row = (
                        identity
                        | {
                            "contrast": contrast,
                            "before": int(part[before].sum()),
                            "after": int(part[after].sum()),
                            "recovered": int((~part[before] & part[after]).sum()),
                            "lost": int((part[before] & ~part[after]).sum()),
                            "unchanged": int(part[before].eq(part[after]).sum()),
                            "draw_key": key,
                        }
                        | interval(estimate, draws)
                    )
                    if row["after"] - row["before"] != row["recovered"] - row["lost"] or row[
                        "recovered"
                    ] + row["lost"] + row["unchanged"] != len(part):
                        raise ValueError(f"transition accounting mismatch: {identity}")
                    effects.append(row)
            for contrast, after, before in CONTRASTS:
                for left, right in combinations(range(len(MODELS)), 2):
                    a, b = [
                        next(
                            r
                            for r in effects
                            if r["contrast"] == contrast
                            and r["tsed_bin"] == t
                            and r["name_bin"] == n
                            and r["model"] == MODELS[m]
                        )
                        for m in (left, right)
                    ]
                    draws = draws_saved[a["draw_key"]] - draws_saved[b["draw_key"]]
                    estimate = a["estimate"] - b["estimate"] if a["estimate"] is not None else None
                    key = f"model_{contrast}_{t}_{n}_{left}_{right}"
                    draws_saved[key] = draws
                    model_differences.append(
                        {
                            "tsed_bin": t,
                            "name_bin": n,
                            "contrast": contrast,
                            "model_left": MODELS[left],
                            "model_right": MODELS[right],
                            "n": a["n"],
                            "draw_key": key,
                        }
                        | interval(estimate, draws)
                    )
    for kind, rows in (("condition_difference", effects), ("model_difference", model_differences)):
        for row in rows:
            if row["ci_status"] != "available":
                issues.append(
                    {
                        "operation": "bootstrap_" + kind,
                        "category": row["ci_status"],
                        "identity": row,
                        "message": "Original or resampled denominator/variation limitation; no replicate discarded.",
                    }
                )
    return rates, effects, model_differences, composition, issues, draws_saved
