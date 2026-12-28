# Rebuilding the experiment

Run commands from the repository root. The [statistical analysis](../README.md#reproduce-the-results) needs only the archived CSVs and a separate analysis environment. Choose a starting point here if you want to inspect or repeat the experiment.

| Goal | Inputs | What you can check |
| --- | --- | --- |
| [Try four pairs](#try-four-pairs) | Synthetic methods, names, vectors and answers | All seven conditions and the batch response parser |
| [Rebuild the study prompts](#rebuild-the-study-prompts) | Two benchmark downloads and archived name assignments | Every naming and detection message, including pair IDs and labels |
| [Run the detectors](#run-the-detectors) | Rebuilt prompts, two sets of weights, GPU resources and paid API access | Fresh model decisions on the study inputs |
| [Generate new names](#generate-new-names) | Benchmark downloads, API access and the detector setup | A new experiment, including embeddings, name assignment and analysis |

The first two paths make no model calls. Keep each run in a separate checkout. Several launchers replace generated files or resume earlier jobs. Never combine a new run with the study snapshots.

## Try four pairs

Use Python 3.14.6. This environment contains the experiment packages. The root environment contains the statistical packages.

```sh
python3.14 -m venv experiment/.venv
experiment/.venv/bin/python -m pip install -e experiment
experiment/.venv/bin/python experiment/example.py build/example
```

Open `build/example/raw` and `build/example/detection/fixture/java` to compare the inputs. The example constructs two positive Java pairs and two negatives. It uses four fixed names, four 2D vectors and a simulated detector that always answers No. It exercises the real parser, matching, renaming, prompt builder and batch merge. Expect four decisions in each of five conditions and two in each of two controls, for 24 in total. Use a new output directory on each run.

## Rebuild the study prompts

Obtain the database from [FEMPDataset](https://github.com/YoshikiHigo/FEMPDataset) and the SCB ZIP from [the benchmark authors](https://github.com/srlabUsask/classical-clone-detector-in-ai-era). Review their terms before use. The following commands download the snapshots used for this check. If a download link changes, obtain the same file from the project page. The script checks both file digests before extraction.

```sh
mkdir -p build
curl -fL 'https://www.dropbox.com/s/7rcg4mso1k755nh/ijadataset.db?dl=1' -o build/ijadataset.db
curl -fL 'https://drive.usercontent.google.com/download?id=1KicfslV02p6GDPPBjZHNlmiXk-9IoGWl&export=download&confirm=t' -o build/scb.zip
experiment/rebuild.sh build/ijadataset.db build/scb.zip
```

The database is about 2.67 GB and the ZIP about 80 MB. The script requires the experiment environment above and an empty workspace for generated data. It performs these checks.

1. [Extract FEMP](../data/femp/src/get_fempdata.py) from a read-only database, read the SCB files, apply [spacing replacements](../data/script/normalize_scb_operator_spacing.py) and [restore file-specific edits](prepare_sources.py). Check [all 5,342 source digests](../data/source_sha256.json).
2. [Parse and match pairs](src/dataset_variants/original.py). The 192 preprocessing failures remain in `experiment/output/dataset_variants/original/errors.jsonl`. Each of the 5,150 positive pairs supplies two methods. Matching uses each method once for a negative pair in the same dataset and language, with seed 20260812. Methods from the same source pair or the same recorded Stack Overflow question cannot be paired. See the [population breakdown](../data/population_flow.csv).
3. [Mask method names](src/dataset_variants/mask.py) and build [10,300 naming prompts](src/rename/good_name/prompts.py). Compare messages and metadata by method ID with the archived request hashes.
4. [Replay the assignments](replay.py). The [archive](../data/assignments) contains generated names, mismatch choices, similarity scores, cutoffs and selection settings. The replay joins each saved name to its verified naming prompt. The local files under `build/naming_projection` are marked as projections. They omit provider IDs and usage logs. Selection manifests use repository-relative pool paths and updated content hashes.
5. Build [41,200 main prompts](src/prompts/clone_detection/builder.py) and [20,600 control prompts](src/additional_experiments/core.py). Compare all 61,800 message lists and associated metadata with [the request digests](../data/assignments/requests.json). Each digest covers a dictionary keyed by the method or pair ID. Paths, run IDs and upstream manifest hashes can change across checkouts.

Inspect `experiment/output/prompts/{method_naming,clone_detection,additional}`. The [condition table](../README.md#population-and-columns) gives the eligible populations. The two reassignment controls use seed 20260827. [Prompt generation](src/prompts/README.md) explains the individual launcher commands.

### What changed between the downloads and the study

The SCB archive and the study inputs differ beyond operator spacing. We reconstructed the following edits by comparing the archived inputs with the download. The saved file hashes verify the resulting bytes. These edits can affect code content.

| SCB files | Study input |
| --- | --- |
| Java Clone52, 130, 212, 282 | Added a semicolon, removed numeric separators, removed an invalid empty-character test and escaped a regex backslash, respectively |
| Java Clone517 and 735 | Removed one assertion line from each file |
| Java Clone682 | Removed a block of test examples |
| Python Clone44, 45 and 46 | Indented line 6 by one tab |

The seven edited Java files also use LF line endings. The replay makes these changes only on local extracted copies. It leaves the downloads untouched.

Two C# name-generation results, `scb/cs/Clone586::0` and `scb/cs/Clone775::0`, came from supplied completed responses. The [recorded overrides](../data/assignments/scb/cs/naming.json) specify the same model and prompt and a 32-token output limit. The provider envelopes are unavailable. The other 10,298 names used a 16-token limit. A fresh run must account for its own incomplete responses.

### Verify structural and name measurements

```sh
experiment/.venv/bin/python -m pair_characteristics.run_analysis --output-dir build/tsed --workers 4
.venv/bin/python analysis/verify_measurements.py --tsed build/tsed/pair_features.csv
```

The second command uses the [root environment](../README.md#reproduce-the-results). [Tree edit similarity](src/pair_characteristics/features.py) uses the Mask methods. The [measurement table](../data/measurements.csv) retains the pre-import TSED, raw Aligned cosine and the historical Aligned value. For 362 pairs, the floating-point cosine was 1.0000000000000002 and the historical calculation stored 1.0. The checker verifies that difference and the CSV import used for the analysis, including donor joins. The historical Original cosine values in the decision matrix retain their original precision. Run `experiment/.venv/bin/python -m unittest discover -s experiment/tests -p test_feature_measurements.py` to replay the Aligned conversion from the archived raw measurements and check the resulting values against all three models, including transferred names. Raw vectors and provider response envelopes are outside the archive.

## Run the detectors

The remaining stages require external resources. Confirm that you can send the benchmark fragments to the provider before running paid jobs. Use the study identifiers below only if you have access to them. Model availability, provider behavior and GPU kernels can change. The archive does not include model weights or immutable checkpoint digests. Record the actual model revision, software and hardware for each new run.

### API setup

Install the adapter separately. Keep keys in a private, trusted `env/.env` at the repository root. The shell wrappers source this file. Use three assignments, one per line, with no spaces around the equals sign.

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

For the archived assignments, run [the rebuild](#rebuild-the-study-prompts) first. For new assignments, finish [name generation](#generate-new-names) instead. The GPT launcher uses 20 main and 15 control batches.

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

The study logs identify the model directories but do not give the checkpoint commit hashes. **The following revisions are examples for a new run.** We checked the file lists and sizes with the download command in dry-run mode on 2026-12-29. We cannot verify that these revisions match the study weights. Keep the exact revisions you use with your run. Review the checkpoints before running the adapters, which allow model-specific code.

```sh
python3.14 -m venv build/hf
build/hf/bin/python -m pip install huggingface_hub==1.28.0
gemma_revision=842da3794eaa0b77d5f08bae87a17459d91ff475
qwen_revision=1cda14dd71a3f47115850eb790f416f165da1cb5
build/hf/bin/hf download google/gemma-4-31B-it --revision "$gemma_revision" --local-dir models/gemma-4-31B-it --dry-run
build/hf/bin/hf download Qwen/Qwen3.6-27B --revision "$qwen_revision" --local-dir models/Qwen3.6-27B --dry-run
```

Remove `--dry-run` from each download command to fetch the files into empty directories. Allow about 118 GB for those two snapshots plus space for dependencies, offload files and results. The download sizes do not specify GPU memory requirements.

Use Linux, Bash 5.1 or later and four CUDA GPUs for [the launcher](../run_gemma_qwen_background.sh). The setup scripts create separate adapter environments with Transformers 5.8.1 and Accelerate 1.13.0. The Qwen setup pins PyTorch 2.11.0 with CUDA 12.6. The Gemma setup uses the CUDA 12.6 package index without an exact PyTorch pin. The historical GPU model, memory capacity, driver and Gemma PyTorch build have not been verified. Save this information for your run.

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

**Observed in the study.** Each detector produced 61,800 decisions in bfloat16. Qwen ran one worker per GPU pair, with 31,248 decisions on devices 0,1 and 30,552 on devices 2,3. Gemma used four devices. It produced 61,780 decisions with the regular device map and caching enabled. For 20 decisions, CUDA memory exhaustion triggered the declared recovery sequence. Those decisions came from four-way tensor parallelism with caching disabled. Both Gemma paths recorded SDPA attention. Recovery counts describe that run and can vary by hardware.

### Collect and analyze

With the archived names, use these commands after all three detectors finish. The collector compares prompts against the study digests before reusing the archived measurements. It validates the 105 result files, the corresponding error streams, exact model and pair identities, labels, configurations, messages and Yes/No answers. A missing or duplicate response stops the run. The archive excludes the full response files, which contain benchmark code.

```sh
experiment/.venv/bin/python experiment/collect.py --destination build/run.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python analysis/analyze_run.py build/run.csv build/new-analysis
```

Use `--verify-snapshot` on the collector only to test equality with the historical decisions. The analysis writes into a new directory and retains the study's population and comparison checks. A new run can fail those checks. Inspect its `run.json` and the affected groups before interpreting results.

## Generate new names

Start in a clean checkout with the two downloads, the experiment environment and [API setup](#api-setup). Run the following commands in place of the archived replay.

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

Now run [both detector workflows](#run-the-detectors). To recompute the original-name embeddings, first prepare their input.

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

[Fresh measurements](features.py) write `build/measurements.csv` before importing the values for analysis. The table preserves the raw Aligned cosine in `aligned_raw` and the study metric in `aligned_archived`. The original implementation bounded the Aligned value to [−1, 1] after computing the cosine. It used the unbounded result for Original names. The fresh workflow applies that same distinction and rejects nonfinite Aligned values. The CSV import uses pandas 3.0.5 for Aligned and TSED, as in the original analysis. Transferred names use their donor's imported Aligned value. Keep both the CSV and `build/features.json` for auditing. Regenerate these files in a clean directory if you created them with an earlier version.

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
