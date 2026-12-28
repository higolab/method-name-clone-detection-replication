# Model inference

[Experiment setup](README.md#setup) · [API setup](#api-setup) · [Local detectors](#local-detectors) · [Collect results](#collect-and-analyze) · [Generate new names](#generate-new-names) · [Tests](#tests)

Run from the repository root. Use a fresh checkout for each full run. For statistical analysis, also install the [root environment](../README.md#reproduce-the-results).

## Run the detectors

Confirm that you can send the benchmark fragments to the provider before running paid jobs. Use the study identifiers below only if you have access to them.

Model availability, provider behavior and GPU kernels can change. The archive does not include model weights or immutable checkpoint digests. Record the actual model revision, software and hardware for each new run.

### API setup

Install the adapter separately. Keep keys in a private, trusted `env/.env` at the repository root. The shell wrappers source this file. Create the directory if needed. Use one assignment per line.

```text
OPENAI_MODEL=gpt-5.6-sol
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
OPENAI_API_KEY=replace_with_your_own_key
```

```sh
experiment/.venv/bin/python -m pip install -e 'experiment[openai]'
gpt=experiment/src/inference/adapters/closed/gpt-5_6_sol
"$gpt/setup.sh" --install-libs
export OPENAI_MODEL=gpt-5.6-sol
export OPENAI_EMBEDDING_MODEL=text-embedding-3-large
```

### GPT detector

Start with [rebuilt study prompts](rebuild.md) or [generate new names](#generate-new-names). The GPT launcher uses 20 main and 15 control batches.

```sh
main=experiment/src/inference/adapters/closed/gpt-5_6_sol/run_pipeline.sh
controls=experiment/src/additional_experiments/run_gpt_pipeline.sh
"$main" prepare
"$controls" prepare
```

Review the requests in the adapter's local `.batch` folder. For each launcher, run the following stages separately in order. Each `submit` sends inputs to the provider and can incur charges.

| Stage | Main | Controls |
| --- | --- | --- |
| Send paid requests | `"$main" submit` | `"$controls" submit` |
| Check until completed | `"$main" status` | `"$controls" status` |
| Retrieve responses | `"$main" download` | `"$controls" download` |
| Validate and merge | `"$main" merge` | `"$controls" merge` |

The [batch adapter](src/inference/adapters/closed/gpt-5_6_sol/batch_core.py) sends messages with reasoning effort `none` and a 16-token output limit. Its common generation record also lists temperature 0, top-p 1 and top-k 1. The adapter does not send these three sampling parameters to the API.

### Local detectors

The [Gemma adapter](src/inference/adapters/oss/gemma4/infer.py) and [Qwen adapter](src/inference/adapters/oss/qwen3_6/infer.py) load complete checkpoints from the directories below. The study read them from lab storage. This package uses paths relative to the repository root and ignores `models/` in Git. No weights are required for the example, prompt replay or archived analysis.

| Official model | Local directory | Example download |
| --- | --- | ---: |
| [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | `models/gemma-4-31B-it/` | 62.6 GB |
| [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | `models/Qwen3.6-27B/` | 55.6 GB |

The study logs identify the model directories but do not give the checkpoint commit hashes. **The following revisions are examples for a new run.** We checked the file lists and sizes with the download command in dry-run mode on 2026-12-29. We cannot verify that these revisions match the study weights.

Keep the exact revisions you use with your run. Review the checkpoints before running the adapters, which allow model-specific code.

```sh
python3.14 -m venv build/hf
build/hf/bin/python -m pip install huggingface_hub==1.28.0
gemma_revision=842da3794eaa0b77d5f08bae87a17459d91ff475
qwen_revision=1cda14dd71a3f47115850eb790f416f165da1cb5
build/hf/bin/hf download google/gemma-4-31B-it --revision "$gemma_revision" --local-dir models/gemma-4-31B-it --dry-run
build/hf/bin/hf download Qwen/Qwen3.6-27B --revision "$qwen_revision" --local-dir models/Qwen3.6-27B --dry-run
```

Remove `--dry-run` from each download command to fetch the files into empty directories. Allow about 118 GB for those two snapshots plus space for dependencies, offload files and results. The download sizes do not specify GPU memory requirements.

Use Linux, Bash 5.1 or later and four CUDA GPUs for [the launcher](../run_gemma_qwen_background.sh). The setup scripts create separate adapter environments with Transformers 5.8.1 and Accelerate 1.13.0. The Qwen setup pins PyTorch 2.11.0 with CUDA 12.6. The Gemma setup uses the CUDA 12.6 package index without an exact PyTorch pin.

The historical GPU model, memory capacity, driver and Gemma PyTorch build have not been verified. Save this information for your run.

```sh
oss=experiment/src/inference/adapters/oss
"$oss/gemma4/setup.sh" --install-libs
"$oss/qwen3_6/setup.sh" --install-libs
mkdir -p build/runtime
printf 'Gemma %s\nQwen %s\n' "$gemma_revision" "$qwen_revision" > build/runtime/revisions.txt
nvidia-smi > build/runtime/gpus.txt
for detector in gemma4 qwen3_6; do
  "$oss/$detector/.venv/bin/python" -m pip freeze > "build/runtime/$detector.txt"
done
HF_HUB_OFFLINE=1 bash run_gemma_qwen_background.sh
```

The launcher runs in the foreground and writes logs in the adapter directories. It processes the main and control prompts separately. Each detector has a 16-token output limit. Check the result metadata and separate error files before collecting decisions.

**Observed in the study.** Each detector produced 61,800 decisions in bfloat16. Qwen ran one worker per GPU pair, with 31,248 decisions on devices 0,1 and 30,552 on devices 2,3.

Gemma used four devices. It produced 61,780 decisions with the regular device map and caching enabled. For 20 decisions, CUDA memory exhaustion triggered the declared recovery sequence. Those decisions came from four-way tensor parallelism with caching disabled. Both Gemma paths recorded SDPA attention. Recovery counts describe that run and can vary by hardware.

### Collect and analyze

For new names, use [fresh measurements](#fresh-measurements) instead.

With the archived names, use these commands after all three detectors finish. The collector compares prompts against the study digests before reusing the archived measurements.

It validates the 105 result files, the corresponding error streams, exact model and pair identities, labels, configurations, messages and Yes/No answers. A missing or duplicate response stops the run. The archive excludes the full response files, which contain benchmark code.

```sh
experiment/.venv/bin/python experiment/collect.py --destination build/run.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python analysis/analyze_run.py build/run.csv build/new-analysis
```

Use `--verify-snapshot` on the collector only to test equality with the historical decisions. The analysis writes into a new directory and retains the study's population and comparison checks. A new run can fail those checks. Inspect its `run.json` and the affected groups before interpreting results.

## Generate new names

Complete the [experiment setup](README.md#setup), [benchmark downloads](rebuild.md#download-the-benchmarks) and [API setup](#api-setup). Run the following commands in place of the archived replay.

```sh
py=experiment/.venv/bin/python
"$py" experiment/prepare_sources.py build/ijadataset.db build/scb.zip
"$py" -m dataset_variants.run mask
experiment/src/prompts/run_pipeline.sh method-naming
rename=experiment/src/rename/run_pipeline.sh
"$rename" prepare
```

The [naming launcher](src/rename/run_pipeline.sh) accepts one stage at a time. Use `"$rename" STAGE` for each entry below. Inspect the manifests and responses between steps.

1. Run `submit` (paid), poll `status`, then run `download`, `merge` and `apply-good-name`.
2. Run `prepare-embeddings`, `submit-embeddings` (paid), poll `status-embeddings`, then run `download-embeddings` and `merge-embeddings`. Each group has a separate pool of unique generated names. Requests contain up to 128 names.
3. Run `select-mismatch` and `apply-mismatch`. The [selector](src/rename/semantic_mismatch_name/select.py) excludes the method's own generated name, then samples under a reuse cap from the bottom quarter by similarity, including ties at the cutoff. The selection seed is 0. The study used 3,072-dimensional vectors.

```sh
experiment/src/prompts/run_pipeline.sh clone-detection
experiment/src/additional_experiments/run_pipeline.sh
```

Now run the [GPT detector](#gpt-detector) and [local detectors](#local-detectors). Return here to collect results with fresh measurements.

### Fresh measurements

Prepare the original-name embeddings.

```sh
"$py" -m additional.original_name_similarity.run prepare --records experiment/output/dataset_variants/original/records.jsonl --output-dir build/original_names
```

Check for 10,300 pairs, 3,151 unique original names and zero errors. Run `"$py" -m additional.original_name_similarity.run STAGE --output-dir build/original_names` with `submit` (paid), `status` until complete and `download`, in that order. Then run the structural measurement once and collect the fresh features and decisions.

```sh
"$py" -m pair_characteristics.run_analysis --output-dir build/tsed --workers 4
"$py" experiment/features.py build
"$py" experiment/collect.py --fresh-features build/features.json --destination build/new-names.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python analysis/analyze_run.py build/new-names.csv build/new-analysis
```

[Fresh measurements](features.py) write `build/measurements.csv` before importing the values for analysis. The table preserves the raw Aligned cosine in `aligned_raw` and the study metric in `aligned_archived`.

The original implementation bounded the Aligned value to [−1, 1] after computing the cosine. It used the unbounded result for Original names. The fresh workflow applies that same distinction and rejects nonfinite Aligned values.

The CSV import uses pandas 3.0.5 for Aligned and TSED, as in the original analysis. Transferred names use their donor's imported Aligned value. Keep both the CSV and `build/features.json` for auditing. Regenerate these files in a clean directory if you created them with an earlier version.

## Tests

```sh
experiment/.venv/bin/python -m unittest discover -s experiment/tests
experiment/.venv/bin/python -m unittest discover -s experiment/src/inference/adapters/closed/gpt-5_6_sol/tests
```

The Qwen transfer test requires the model dependencies. After installing the local detector environments, run the following tests with those interpreters. The tests simulate model operations. They do not measure GPU inference performance.

```sh
oss=experiment/src/inference/adapters/oss
PYTHONPATH=experiment/src "$oss/gemma4/.venv/bin/python" -m unittest discover -s "$oss/gemma4/tests"
PYTHONPATH=experiment/src "$oss/qwen3_6/.venv/bin/python" -m unittest discover -s experiment/tests -p test_qwen_cuda_transfer.py
```
