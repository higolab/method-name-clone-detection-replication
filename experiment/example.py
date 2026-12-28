import sys
from pathlib import Path
from dataset_variants.original import build_original_variant, SourceSet, ParseContext
from dataset_variants.mask import build_mask_variant
from prompts.run import run_method_naming_prompts, MethodNamingRunConfig, run_clone_detection_prompt_batch,CloneDetectionBatchConfig,CLONE_DETECTION_CONDITIONS
from rename.good_name.run import GoodNameRunConfig,run_good_name_variant
from rename.good_name.embedding_artifacts import NameEmbeddingConfig, NamePoolArtifact,read_good_name_input,write_name_pool_artifact
from rename.good_name.embedding_validation import ValidatedEmbedding
from rename.semantic_mismatch_name.selection_run import SemanticMismatchSelectionConfig,run_semantic_mismatch_selection
from rename.semantic_mismatch_name.variant_run import SemanticMismatchApplyConfig,run_semantic_mismatch_apply
from additional_experiments.core import EXPERIMENTS
from additional_experiments.run import RunConfig,run
from lib.data import read_jsonl
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment/src/inference/adapters/closed/gpt-5_6_sol"))
from batch_core import prepare_batch,batch_destination,merge_batch_output


MODEL = "fixture-model"
EMBEDDING = "fixture-embedding"
ANSWERS = {
    "fixture/java/Clone0::0": "addOne",
    "fixture/java/Clone0::1": "increment",
    "fixture/java/Clone1::0": "twice",
    "fixture/java/Clone1::1": "doubleValue",
}
VECTORS = {"addOne": [1., 0.], "increment": [0., 1.],
           "twice": [-1., 0.], "doubleValue": [0., -1.]}


def simulate(folder, condition, output, naming=False):
    prompts = list(read_jsonl(folder / "prompts.jsonl"))
    prepared = prepare_batch(prompts, [], MODEL, condition)
    responses = []
    for prompt in prompts:
        answer = ANSWERS[prompt["metadata"]["id"]] if naming else "No"
        responses.append({
            "custom_id": prompt["id"], "error": None,
            "response": {"status_code": 200, "request_id": "fixture-" + prompt["id"],
                         "body": {"id": "fixture-" + prompt["id"], "model": MODEL,
                                  "status": "completed",
                                  "output": [{"type": "message", "content": [
                                      {"type": "output_text", "text": answer}]}],
                                  "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}},
        })
    dest = output / batch_destination(prompts[0], condition)
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = merge_batch_output(prepared.manifest, responses, [], dest, prompts, MODEL)
    if result.succeeded != len(prompts) or result.written != len(prompts):
        raise ValueError(result)
    return dest


def check(result):
    if result.error_count:
        raise ValueError(result)


def build_variants(root):
    raw = root / "raw"
    raw.mkdir(parents=True)
    for i, (left, right) in enumerate([("x + 1", "1 + x"), ("x * 2", "x + x")]):
        (raw / f"Clone{i}.java").write_text(
            f"class Example{i} {{ int first(int x) {{ return {left}; }} "
            f"int second(int x) {{ return {right}; }} }}\n")
    variants = root / "variants"
    original, mask, aligned = (variants / k for k in ("original", "mask", "good_name"))
    group = ("fixture", "java")
    source = SourceSet(*group, raw, ParseContext.COMPILATION_UNIT)
    result = build_original_variant((source,), original)
    check(result)
    if (result.clone_count, result.nonclone_count) != (2, 2):
        raise ValueError(result)
    check(build_mask_variant(original, mask))
    names = root / "naming"
    check(run_method_naming_prompts(MethodNamingRunConfig(*group, "mask", mask, names)))
    answers = simulate(names, "mask", root / "mock_naming", naming=True)
    check(run_good_name_variant(GoodNameRunConfig(*group, mask, answers, aligned)))
    pool, selection = root / "pool", root / "selection"
    cfg = NameEmbeddingConfig(*group, EMBEDDING, aligned, pool)
    src = read_good_name_input(cfg)
    vectors = {k: ValidatedEmbedding(k, EMBEDDING, v, 1.) for k, v in VECTORS.items()}
    artifact = NamePoolArtifact(inputs=src.inputs, method_rows=src.method_rows,
                                unique_rows=src.unique_rows, embeddings=vectors,
                                requested_count=len(vectors), generated_count=len(vectors),
                                dependencies={"good_name_manifest": src.manifest_hash})
    pool.mkdir()
    write_name_pool_artifact(pool, cfg, artifact)
    check(run_semantic_mismatch_selection(SemanticMismatchSelectionConfig(
        *group, EMBEDDING, pool, selection)))
    check(run_semantic_mismatch_apply(SemanticMismatchApplyConfig(
        *group, EMBEDDING, mask, selection, variants / "semantic_mismatch_name")))
    return variants


def main(root):
    variants = build_variants(root)
    group = ("fixture", "java")
    prompts = root / "detection"
    paths = tuple((c, variants / c) for c in CLONE_DETECTION_CONDITIONS)
    for result in run_clone_detection_prompt_batch(CloneDetectionBatchConfig(
            *group, variants, paths, prompts)):
        check(result)
    for condition in EXPERIMENTS:
        folder = prompts / "fixture/java" / condition
        count, errors = run(RunConfig(condition, *group, variants / "good_name", folder))
        if errors:
            raise ValueError(f"{condition}: {count} successes, {errors} errors")
    for condition in (*CLONE_DETECTION_CONDITIONS, *EXPERIMENTS):
        dest = simulate(prompts / "fixture/java" / condition, condition, root / "mock_detection")
        rows = list(read_jsonl(dest))
        expected = 2 if condition in ("pair_level_shuffled_good_name", "similar_but_wrong_name") else 4
        if len(rows) != expected or any(r["text"] != "No" for r in rows):
            raise ValueError(f"wrong mock outputs: {condition}")
        print(f"{condition}: {len(rows)} simulated decisions")
    print(f"Offline example only. Inspect {root}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run offline with synthetic methods and fixed answers.")
    parser.add_argument("new_directory", type=Path)
    main(parser.parse_args().new_directory.resolve())
