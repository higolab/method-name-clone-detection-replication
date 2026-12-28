# Experiment guide

Run commands from the repository root. To check the paper’s results, use the [saved decisions](../README.md#reproduce-the-results).

## Setup

Use Python 3.14.6. The experiment uses `experiment/.venv`. Statistical analysis uses `.venv` at the repository root.

```sh
python3.14 -m venv experiment/.venv
experiment/.venv/bin/python -m pip install -e experiment
```

## Try four pairs

```sh
experiment/.venv/bin/python experiment/example.py build/example
```

Expect 24 simulated decisions across seven conditions. The demo uses four synthetic Java pairs, fixed names and vectors, and a detector that always answers No.

Compare `build/example/raw/` with `build/example/detection/fixture/java/`. Use a new output directory for each run.

## Full experiment

| Goal | Requirements |
| --- | --- |
| [Rebuild the study prompts](rebuild.md) | Two benchmark downloads, no model calls |
| [Run the detectors](inference.md) | Study prompts, local [GPU models](inference.md#local-detectors) and paid API access |
| [Generate new names](inference.md#generate-new-names) | Benchmark downloads, GPUs and paid API access |
| [Run tests](inference.md#tests) | Experiment environment, plus model dependencies for GPU adapter tests |

## Source directories

| Under [experiment/src/](src/) | Purpose |
| --- | --- |
| [dataset_variants/](src/dataset_variants/) | Parse methods, construct negative pairs and mask names |
| [prompts/](src/prompts/README.md) | Build naming and main detection prompts |
| [rename/](src/rename/) | Apply generated names and select mismatched names |
| [additional_experiments/](src/additional_experiments/) | Build the three controls for name-only and transferred names |
| [inference/](src/inference/) | Run the three model adapters |
| [additional/original_name_similarity/](src/additional/original_name_similarity/) | Request embeddings to measure original name similarity |
| [pair_characteristics/](src/pair_characteristics/) | Measure structural similarity |

`experiment/output/` holds intermediate files for the next stage. `build/` holds downloads, measurements and analysis results. Use a separate checkout for each full run to avoid overwriting files or resuming earlier jobs.
