# Prompt generation

Prompt artifacts are generated from complete canonical dataset variants. Run the
pipeline from either the repository root or another working directory; the script
resolves the repository root from its own location.

## Setup

Create the experiment environment before running either stage:

```bash
cd experiment
python3 -m venv .venv
.venv/bin/pip install -e .
cd ..
```

Prompt generation is offline and does not require an OpenAI API key.

## Method-naming prompts

Generate mask method-naming prompts for the five declared dataset/language groups:

```bash
experiment/src/prompts/run_pipeline.sh method-naming
```

The stage reads the aggregate canonical mask artifact at
`experiment/output/dataset_variants/mask` and writes one artifact per group under:

```text
experiment/output/prompts/method_naming/<dataset>/<language>/mask/
```

It generates five prompt artifacts in total. Each output directory contains
`prompts.jsonl`, `errors.jsonl`, and `manifest.json`.

## Clone-detection prompts

Generate all four clone-detection conditions for the five declared groups:

```bash
experiment/src/prompts/run_pipeline.sh clone-detection
```

For each group, the stage explicitly reads these variants:

```text
original                 experiment/output/dataset_variants/original
mask                     experiment/output/dataset_variants/mask
good_name                experiment/output/dataset_variants/good_name/<dataset>/<language>
semantic_mismatch_name   experiment/output/dataset_variants/semantic_mismatch_name/<dataset>/<language>
```

It validates all four variants for a group before publishing that group's prompts.
The stage writes 20 prompt artifacts in total under:

```text
experiment/output/prompts/clone_detection/<dataset>/<language>/<condition>/
```

Each output directory contains `prompts.jsonl`, `errors.jsonl`, and
`manifest.json`.

## Dry run and replacement

Inspect the exact five commands for either stage without reading variants or
writing outputs:

```bash
experiment/src/prompts/run_pipeline.sh --dry-run method-naming
experiment/src/prompts/run_pipeline.sh --dry-run clone-detection
```

Normal execution passes `--replace` explicitly. Existing prompt artifact
directories are regenerated from their declared canonical inputs. A missing or
invalid input fails clearly; the script does not select an alternate input or
condition.

There is intentionally no combined `all` stage. Method naming must occur before
good-name generation, while clone-detection prompt generation requires the
completed good-name and semantic-mismatch variants.
