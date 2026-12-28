# Rebuild the study prompts

Complete the [experiment setup](README.md#setup) first. Run from the repository root in a clean checkout. No model calls are required.

## Download the benchmarks

Obtain the database from [FEMPDataset](https://github.com/YoshikiHigo/FEMPDataset) and the SCB ZIP from [the benchmark authors](https://github.com/srlabUsask/classical-clone-detector-in-ai-era). Review their terms before use. The following commands download the snapshots used for this check. If a download link changes, obtain the same file from the project page.

```sh
mkdir -p build
curl -fL 'https://www.dropbox.com/s/7rcg4mso1k755nh/ijadataset.db?dl=1' -o build/ijadataset.db
curl -fL 'https://drive.usercontent.google.com/download?id=1KicfslV02p6GDPPBjZHNlmiXk-9IoGWl&export=download&confirm=t' -o build/scb.zip
```

## Replay saved names

For [new names](inference.md#generate-new-names), stop after the downloads. To replay the study, run the following command.

```sh
experiment/rebuild.sh build/ijadataset.db build/scb.zip
```

The script checks the 2.67 GB database and 80 MB ZIP before extraction.

1. [Extract FEMP](../data/femp/src/get_fempdata.py) from a read-only database, read the SCB files, apply [spacing replacements](../data/script/normalize_scb_operator_spacing.py) and [restore file-specific edits](prepare_sources.py). Check [all 5,342 source digests](../data/source_sha256.json).
2. [Parse and match pairs](src/dataset_variants/original.py). The 192 preprocessing failures remain in `experiment/output/dataset_variants/original/errors.jsonl`.

   Each of the 5,150 positive pairs supplies two methods. Matching uses each method once for a negative pair in the same dataset and language, with seed 20260812. Methods from the same source pair or the same recorded Stack Overflow question cannot be paired. See the [population breakdown](../data/population_flow.csv).
3. [Mask method names](src/dataset_variants/mask.py) and build [10,300 naming prompts](src/rename/good_name/prompts.py). Compare messages and metadata by method ID with the archived request hashes.
4. [Replay the assignments](replay.py). The [archive](../data/assignments) contains generated names, mismatch choices, similarity scores, cutoffs and selection settings. The replay joins each saved name to its verified naming prompt.

   The local files under `build/naming_projection` are marked as projections. They omit provider IDs and usage logs. Selection manifests use repository-relative pool paths and updated content hashes.
5. Build [41,200 main prompts](src/prompts/clone_detection/builder.py) and [20,600 control prompts](src/additional_experiments/core.py). Compare all 61,800 message lists and associated metadata with [the request digests](../data/assignments/requests.json).

   Each digest covers a dictionary keyed by the method or pair ID. Paths, run IDs and upstream manifest hashes can change across checkouts.

Inspect `experiment/output/prompts/{method_naming,clone_detection,additional}`. The [condition table](../analysis/results.md#population-and-columns) gives the eligible populations. The two reassignment controls use seed 20260827. [Prompt generation](src/prompts/README.md) explains the individual launcher commands.

## What changed between the downloads and the study

The SCB archive and the study inputs differ beyond operator spacing. We reconstructed the following edits by comparing the archived inputs with the download. The saved file hashes verify the resulting bytes. These edits can affect code content.

| SCB files | Study input |
| --- | --- |
| Java Clone52, 130, 212, 282 | Added a semicolon, removed numeric separators, removed an invalid empty-character test and escaped a regex backslash, respectively |
| Java Clone517 and 735 | Removed one assertion line from each file |
| Java Clone682 | Removed a block of test examples |
| Python Clone44, 45 and 46 | Indented line 6 by one tab |

The seven edited Java files also use LF line endings. The replay makes these changes only on local extracted copies. It leaves the downloads untouched.

Two C# name-generation results, `scb/cs/Clone586::0` and `scb/cs/Clone775::0`, came from supplied completed responses.

The [recorded overrides](../data/assignments/scb/cs/naming.json) specify the same model and prompt and a 32-token output limit. The provider envelopes are unavailable. The other 10,298 names used a 16-token limit. A fresh run must account for its own incomplete responses.

## Verify structural and name measurements

```sh
experiment/.venv/bin/python -m pair_characteristics.run_analysis --output-dir build/tsed --workers 4
.venv/bin/python analysis/verify_measurements.py --tsed build/tsed/pair_features.csv
```

The second command uses the [root environment](../README.md#reproduce-the-results). [Tree edit similarity](src/pair_characteristics/features.py) uses the Mask methods.

The [measurement table](../data/measurements.csv) retains the pre-import TSED, raw Aligned cosine and the historical Aligned value. For 362 pairs, the floating-point cosine was 1.0000000000000002 and the historical calculation stored 1.0.

The checker verifies that difference and the CSV import used for the analysis, including donor joins. The historical Original cosine values in the decision matrix retain their original precision.

Check the Aligned conversion for all three models, including transferred names.

```sh
experiment/.venv/bin/python -m unittest discover -s experiment/tests -p test_feature_measurements.py
```

The archive excludes raw vectors and provider response envelopes. To run the models on the rebuilt prompts, continue to [inference](inference.md).
