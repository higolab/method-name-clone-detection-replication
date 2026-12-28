import numpy as np
import pandas as pd
from bootstrap import centered_bootstrap_p
from protocol import planned_holm, scopes

FAMILY = "A_group:all"
PLANNED_TESTS = 36
SAMPLES = 10_000
SEED = 20260913


def transition_draws(frame, samples, seed):
    if frame.empty or samples < 2:
        raise ValueError("transition bootstrap requires pairs and at least two samples")
    if frame.cell.nunique() != 1 or frame.gold.nunique() != 1:
        raise ValueError("transition bootstrap requires one class x dataset-language")
    keys = ["pair_id", "model"]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("missing or duplicate pair-model identity")
    columns = ["mask_correct", "name_correct", "changed"]
    if not frame[columns].isin([False, True]).all().all():
        raise ValueError("transition bootstrap requires binary correctness and change values")
    models = sorted(frame.model.unique())
    pairs = sorted(frame.pair_id.unique())
    if len(frame) != len(models) * len(pairs):
        raise ValueError("transition bootstrap requires all models for every pair")
    values = frame.sort_values(keys)[columns].to_numpy(dtype=bool).reshape(len(pairs), len(models), 3)
    eligible = np.stack(
        [
            np.stack(
                [(values[:, :, 0] == mask) & (values[:, :, 1] == name) for name in (False, True)],
                axis=2,
            )
            for mask in (False, True)
        ],
        axis=2,
    )
    events = eligible & values[:, :, 2, None, None]
    vectors = np.stack([eligible, events], axis=4).reshape(len(pairs), -1)
    patterns, counts = np.unique(vectors, axis=0, return_counts=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = rng.multinomial(len(pairs), counts / len(pairs), size=samples)
    totals = np.vstack([counts, weights]) @ patterns.astype(np.int64)
    return models, totals.reshape(samples + 1, len(models), 2, 2, 2)


def pooled_result(counts, identity, samples):
    denominators, events = counts[:, :, 0], counts[:, :, 1]
    rates = [
        None if denominators[0, g] == 0 else float(events[0, g] / denominators[0, g]) for g in (0, 1)
    ]
    valid = np.all(denominators[1:] > 0, axis=1)
    row = dict(
        **identity,
        aggregation="pooled_counts",
        contrast="Name-only correct minus Name-only incorrect",
        eligible_incorrect=int(denominators[0, 0]),
        eligible_correct=int(denominators[0, 1]),
        events_incorrect=int(events[0, 0]),
        events_correct=int(events[0, 1]),
        incorrect_rate=rates[0],
        correct_rate=rates[1],
        estimate=None,
        ci_low=None,
        ci_high=None,
        raw_p=None,
        se=None,
        requested_draws=samples,
        valid_draws=int(valid.sum()),
        invalid_draws=int((~valid).sum()),
        family=FAMILY,
        status="not_estimable",
        message="",
    )
    errors = []
    for draw, group in np.argwhere(denominators == 0):
        errors.append(
            dict(
                **identity,
                operation="pooled_transition_rate" if draw == 0 else "bootstrap_pooled_transition_rate",
                category="empty_observed_group" if draw == 0 else "empty_bootstrap_group",
                error_type="ZeroDivisionError",
                draw=int(draw),
                name_correct=bool(group),
                message="Pooled transition-specific denominator is zero; no observations or draws discarded",
            )
        )
    if any(rate is None for rate in rates):
        row["message"] = "Empty observed pooled group"
    else:
        row["estimate"] = rates[1] - rates[0]
        if not valid.all():
            row.update(
                status="inference_unavailable",
                message=f"{int((~valid).sum())}/{samples} draws have an empty pooled group",
            )
        else:
            differences = events[1:, 1] / denominators[1:, 1] - events[1:, 0] / denominators[1:, 0]
            low, high = np.quantile(differences, [0.025, 0.975], method="linear")
            p = centered_bootstrap_p(differences, row["estimate"])
            row.update(
                status="estimated",
                ci_low=float(low),
                ci_high=float(high),
                raw_p=p,
                se=float(np.std(differences, ddof=1)),
            )
    return row, errors


def compare_pooled_transition_groups(addition, samples, seed):
    keys = ["pair_id", "model", "cell", "gold"]
    if (
        addition.empty
        or addition[keys].isna().any().any()
        or addition.duplicated(["pair_id", "model"]).any()
    ):
        raise ValueError("Missing or duplicate pair-model identity")
    if (addition.groupby("pair_id")[["gold", "cell"]].nunique() != 1).any().any():
        raise ValueError("Inconsistent pair class or dataset-language")
    if not addition.gold.isin(["Clone", "NonClone"]).all():
        raise ValueError("Undeclared target class")
    models, cells = sorted(addition.model.unique()), sorted(addition.cell.unique())
    reference = pd.DataFrame([(m, c) for m in models for c in cells], columns=["model", "cell"])
    rows, cell_rows, draws, errors = [], [], {}, []
    for gold, population in addition.groupby("gold", sort=True):
        if set(population.cell) != set(cells):
            raise ValueError(f"class={gold}: missing input dataset-language")
        counts_by_cell = {}
        for cell, group in population.groupby("cell", sort=True):
            block_seed = seed + len(draws)
            observed_models, counts = transition_draws(group, samples, block_seed)
            if observed_models != models:
                raise ValueError(f"class={gold};cell={cell}: missing input models")
            draws[(gold, cell)] = counts
            for i, model in enumerate(models):
                counts_by_cell[(model, cell)] = counts[:, i]
                for mask, transition in enumerate(("improvement", "worsening")):
                    for g in (0, 1):
                        n, event = map(int, counts[0, i, mask, g])
                        cell_rows.append(
                            {
                                "gold": gold,
                                "cell": cell,
                                "model": model,
                                "transition": transition,
                                "mask_correct": bool(mask),
                                "name_correct": bool(g),
                                "input_pairs": group.pair_id.nunique(),
                                "eligible": n,
                                "events": event,
                                "unchanged": n - event,
                                "empty_draws": int(np.sum(counts[1:, i, mask, g, 0] == 0)),
                                "samples": samples,
                                "seed": block_seed,
                            }
                        )
        for scope, level, ref in scopes(reference):
            selected_keys = list(ref.itertuples(index=False, name=None))
            selected = population.loc[population.model.isin(ref.model) & population.cell.isin(ref.cell)]
            counts = np.stack([counts_by_cell[key] for key in selected_keys]).sum(axis=0)
            for mask, transition in enumerate(("improvement", "worsening")):
                identity = {
                    "gold": gold,
                    "scope": scope,
                    "level": level,
                    "transition": transition,
                    "fixed_cells": len(selected_keys),
                    "observations": len(selected),
                    "unique_targets": selected.pair_id.nunique(),
                    "base_seed": seed,
                }
                row, failures = pooled_result(counts[:, mask], identity, samples)
                rows.append(row)
                errors.extend(failures)
    return planned_holm(rows), cell_rows, draws, errors


def validate_outcomes(frame):
    columns = ["expected", "mask", "name_only", "aligned", "mask_correct", "name_correct", "changed"]
    if not frame[columns].isin([False, True]).all().all():
        raise ValueError("Nonbinary matched outcome")
    if (
        not frame.expected.eq(frame.gold.eq("Clone")).all()
        or not frame.cell.eq(frame.dataset + "/" + frame.language).all()
    ):
        raise ValueError("Class or dataset-language identity mismatch")
    for field, expected in (
        ("mask_correct", frame["mask"].eq(frame.expected)),
        ("name_correct", frame.name_only.eq(frame.expected)),
        ("changed", frame.aligned.ne(frame["mask"])),
    ):
        if not frame[field].eq(expected).all():
            raise ValueError(f"{field} differs from saved predictions")
