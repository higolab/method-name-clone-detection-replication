# Prompt generation

Complete the [experiment setup](../../README.md#setup) first. Both stages run offline from the repository root.

| Stage | Required variants | Output under `experiment/output/prompts/` |
| --- | --- | --- |
| `method-naming` | Mask | `method_naming/<dataset>/<language>/mask/` |
| `clone-detection` | Original, Mask, Aligned and Mismatch | `clone_detection/<dataset>/<language>/<condition>/` |

Preview the commands for the five dataset and language groups.

```sh
experiment/src/prompts/run_pipeline.sh --dry-run method-naming
experiment/src/prompts/run_pipeline.sh --dry-run clone-detection
```

Remove `--dry-run` to run a stage. **Each stage replaces its existing prompt files.** Between stages, [generate names](../../inference.md#generate-new-names) or run `experiment/.venv/bin/python experiment/replay.py apply` with the saved names.

The launcher reads `original/` and `mask/` directly under `experiment/output/dataset_variants/`. It reads `good_name/` and `semantic_mismatch_name/` by dataset and language.

Each output directory contains `prompts.jsonl`, `errors.jsonl` and `manifest.json`. Expect five naming directories and 20 main detection directories. The [three controls](../additional_experiments/) use a separate launcher.
