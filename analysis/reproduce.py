"""Recompute the tables from model decisions, then compare with the archived outputs."""

import csv
import hashlib
import json
from pathlib import Path

import controls
import numpy as np
import original
import overall
import performance
import reporting
import similarity
import transitions
from inputs import load
from protocol import MODELS, PAIR, validate_environment

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
RESULTS = ROOT / "results"


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def performance_tables(quads, groups):
    output = BUILD / "main"
    strata = performance.summarize_strata(quads)
    metrics = performance.stratum_condition_performance_rows(strata)
    write_table(output / "stratum_condition_performance.csv", metrics)
    write_table(output / "condition_transitions.csv", performance.condition_transition_rows(quads))
    effects, ratio, interactions = performance.fixed_performance_rows(quads, 10_000, 20260630)
    write_table(output / "fixed_scope_effects.csv", effects)
    write_table(output / "gap_ratio.csv", [ratio])
    write_table(output / "model_effect_interactions.csv", interactions)
    control_rows = controls.analyze_control_effects(groups, bootstrap_samples=10_000, seed=20260827)
    write_table(BUILD / "controls/control_effects.csv", control_rows)
    for condition in performance.CONDITIONS:
        selected = [r for r in metrics if r["condition"] == condition]
        mean = sum(r["f1"] for r in selected) / len(selected)
        counts = {k: sum(r[k] for r in selected) for k in ("tp", "fp", "tn", "fn")}
        pooled = performance.f1_from_counts(counts)
        print(f"{condition:25s} mean F1 {mean:.2%}   pooled F1 {pooled:.2%}", flush=True)


def transition_tables(frame):
    output = BUILD / "transitions"
    transitions.validate_outcomes(frame)
    rows, cells, draws, errors = transitions.compare_pooled_transition_groups(
        frame, transitions.SAMPLES, transitions.SEED
    )
    if len(rows) != transitions.PLANNED_TESTS or any(
        r["family"] != transitions.FAMILY or r["planned_family_size"] != transitions.PLANNED_TESTS
        for r in rows
    ):
        raise ValueError("planned Holm family mismatch")
    report = reporting.manuscript_rows(rows, draws)
    write_table(output / "manuscript_comparisons.csv", report)
    write_table(output / "group_comparisons.csv", rows)
    write_table(output / "group_comparison_cells.csv", cells)
    path = output / "group_comparison_errors.jsonl"
    with path.open("w", encoding="utf-8", newline="") as stream:
        for error in errors:
            stream.write(json.dumps(error, sort_keys=True) + "\n")
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
    print(f"Recorded {len(errors)} empty observed or bootstrap groups.", flush=True)


def original_tables(frame, blocks, reference, output):
    paired = {}
    for key, group in frame.groupby(PAIR):
        by_model = group.set_index("model").loc[list(MODELS)]
        row = by_model.iloc[0]
        paired[key] = {
            "pair_id": key[2],
            "cell": original.CELLS.index((row.tsed_bin, row.target_cosine_bin)),
            "original": by_model.original.astype(int).tolist(),
            "aligned": by_model.aligned.astype(int).tolist(),
            "original_cosine": row.original_cosine,
            "aligned_cosine": row.target_cosine,
        }
    samples = similarity.SAMPLES
    counts = np.zeros((samples + 1, len(original.CELLS), 7), dtype=np.int64)
    sums = np.zeros((samples + 1, len(original.CELLS), 3))
    for block in blocks:
        d, lang = block["dataset"], block["language"]
        with np.load(output / block["file"], allow_pickle=False) as saved:
            ids, weights = saved["pair_ids"].tolist(), saved["multiplicities"]
        if ids != sorted(k[2] for k in paired if k[:2] == (d, lang)) or weights.shape != (
            samples,
            len(ids),
        ):
            raise ValueError(f"draw identity mismatch for {d}/{lang}")
        bcounts, bsums = original.aggregate_block([paired[d, lang, i] for i in ids], weights)
        counts += bcounts
        sums += bsums
    ref = reference.reshape(samples + 1, len(original.CELLS), len(MODELS), 4)
    if not np.array_equal(counts[:, :, 0], ref[:, :, 0, 0]) or not np.array_equal(
        counts[:, :, 4:7], ref[:, :, :, 2]
    ):
        raise ValueError("region denominators or Aligned counts differ between analyses")
    results = []
    for i, (t, n) in enumerate(original.CELLS):
        rows, _ = original.summarize_region(counts[:, i], sums[:, i])
        results.extend(dict(code_bin=t, aligned_name_bin=n, **row) for row in rows)
    write_table(output / "original_aligned.csv", results)


def similarity_tables(joint, selection):
    output = BUILD / "similarity"
    selection.groupby(["model", "dataset", "language", "gold", "disposition"]).size().rename(
        "count"
    ).reset_index().to_csv(output / "population_flow.csv", index=False)
    frame, axes = similarity.build_grid(joint)
    (output / "boundaries.json").write_text(json.dumps(axes, sort_keys=True, indent=2) + "\n")
    shape = tuple(len(axes[f]["edges"]) + 1 for f in similarity.FEATURES)
    if shape != (3, 3):
        raise ValueError(f"unexpected similarity grid {shape}")
    counts, blocks = similarity.count_and_resample(
        frame, shape, similarity.SAMPLES, similarity.SEED, output
    )
    rates, effects, differences, composition, issues, draws = similarity.summarize(frame, counts, shape)
    for name, rows in (
        ("rates", rates),
        ("effects", effects),
        ("model_differences", differences),
        ("composition", composition),
    ):
        write_table(output / (name + ".csv"), rows)
    if issues:
        raise ValueError(f"unexpected interval issues: {issues}")
    lookup = {
        (r["tsed_bin"], r["name_bin"], r["model"]): r
        for r in effects
        if r["contrast"] == overall.CONTRAST
    }
    results = []
    for t, n in original.CELLS:
        selected = overall.select_region_draws(draws, lookup, counts, t, n)
        row, _ = overall.summarize_region(counts[:, t, n], selected)
        results.append(
            dict(
                tsed_bin=t,
                name_bin=n,
                contrast=overall.CONTRAST,
                model="overall",
                **row,
                draw_key=f"overall_{t}_{n}",
                operation="mean_paired_model_differences",
                validation="paired_counts_verified",
            )
        )
    (output / "overall_recall.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    original_tables(frame, blocks, counts, output)


def verify_snapshot():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"snapshot checksum mismatch: {name}")


def verify_outputs():
    checked = []
    for folder in ("main", "controls", "transitions", "similarity"):
        for reference in sorted((RESULTS / folder).iterdir()):
            relative = reference.relative_to(RESULTS)
            if reference.read_bytes() != (BUILD / relative).read_bytes():
                raise ValueError(f"output differs from archived result: {relative}")
            checked.append(str(relative))
    return checked


def main():
    BUILD.mkdir(exist_ok=True)
    report = BUILD / "run.json"
    state = {"status": "started", "operation": "validate_environment"}
    report.write_text(json.dumps(state))
    try:
        state["environment"] = validate_environment()
        state["operation"] = "verify_snapshot"
        verify_snapshot()
        state["operation"] = "validate_predictions"
        quads, groups, frame, joint, selection = load(ROOT / "predictions/decisions.csv")
        state.update(
            model_pairs=len(frame),
            pairs=frame.pair_id.nunique(),
            similarity_selection=selection.disposition.value_counts().to_dict(),
        )
        for subdir in ("main", "controls", "transitions", "similarity"):
            (BUILD / subdir).mkdir(exist_ok=True)
        state["operation"] = "performance_tables"
        performance_tables(quads, groups)
        state["operation"] = "transition_tables"
        transition_tables(frame)
        state["operation"] = "similarity_tables"
        similarity_tables(joint, selection)
        state["operation"] = "verify_outputs"
        verify_snapshot()
        state["verified"] = verify_outputs()
        state["status"] = "complete"
        print(f"Verified {len(state['verified'])} result files against the archive.")
    except Exception as error:
        state.update(status="failed", exception_type=type(error).__name__, message=str(error))
        raise
    finally:
        report.write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
