# Method-Name Effects in LLM-Based Type-4 Clone Detection

This package reproduces the statistical analyses from saved model decisions and similarity measurements. It covers 10,300 method pairs, three models and seven naming conditions. Each model evaluated each pair in six applicable conditions, giving 185,400 binary decisions.

Start with [the main comparisons](results/main/fixed_scope_effects.csv) or [the controls](results/controls/control_effects.csv). The [figures](results/figures) are the archived plots from the study. To check the numbers, run the analysis below. No model access, GPU or API key is needed.

## Choose a starting point

- **Check the paper's numbers.** [Run the analysis](#reproduce-the-results) using the saved decisions and measured similarities.
- **Try the experiment without credentials.** [Run four synthetic pairs](experiment/README.md#try-four-pairs) through all seven conditions.
- **Inspect the study prompts.** [Rebuild the inputs](experiment/README.md#rebuild-the-study-prompts) from the benchmark downloads and saved names. This checks all 10,300 naming and 61,800 detection requests without invoking a model.
- **Run new inference.** [Follow the model instructions](experiment/README.md#run-the-detectors) for the study assignments or [generate new names](experiment/README.md#generate-new-names). Live experiments require external services and GPU resources.

## Reproduce the results

Use Python 3.14.6 and the package versions in [requirements.txt](requirements.txt). Run these commands from the repository root in a POSIX shell.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/test_snapshot.py
.venv/bin/python analysis/verify_measurements.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python analysis/reproduce.py
```

The script verifies [SHA256SUMS](SHA256SUMS), reads [decisions.csv](predictions/decisions.csv) and writes the recomputed tables to `build/`. It checks 18 files byte for byte against the archive, including a digest of the empty-group log. It leaves the reference files untouched. Check `build/run.json` for the run status and the list of verified files. A failed run exits with an error. Exact floating-point comparisons can expose differences between numerical environments.

The [experiment guide](experiment/README.md) documents source edits, two supplied naming responses, measurement precision and model settings. The repository includes prompt templates, generated names and assignments. Download benchmark code and model weights separately. Full prompts, provider envelopes, embedding vectors and credentials are excluded. The figures are archived PDFs. The scripts recompute their underlying numerical results.

## Reading the results

The main analysis computes a metric separately for each of the 15 model × dataset–language combinations, then gives each combination equal weight. The pooled analysis sums confusion counts first. The difference matters for Mismatch and Aligned, whose ordering reverses.

| Condition | Mean F1 | Pooled F1 |
| --- | ---: | ---: |
| Mask | 55.30% | 58.67% |
| Original | 59.63% | 62.56% |
| Aligned | 57.21% | 60.23% |
| Mismatch | 55.69% | 61.20% |

The script prints both columns. The [per-combination table](results/main/stratum_condition_performance.csv) gives TP, FP, TN and FN. Metrics and differences in the CSV files are proportions unless the metric explicitly specifies percentage points (`_pp`).

| Question | Numerical results | Archived figures |
| --- | --- | --- |
| RQ1 · Original and Aligned versus Mask | [Main effects](results/main/fixed_scope_effects.csv) | [4](results/figures/Figure_4.pdf), [5](results/figures/Figure_5.pdf) |
| RQ2 · Name-only versus Aligned | [Control effects](results/controls/control_effects.csv) | [6](results/figures/Figure_6.pdf) |
| RQ3 · Mismatch and transferred names versus Aligned | [Main effects](results/main/fixed_scope_effects.csv), [control effects](results/controls/control_effects.csv) | [7](results/figures/Figure_7.pdf), [8](results/figures/Figure_8.pdf), [9](results/figures/Figure_9.pdf) |
| Changes in correctness by Name-only outcome | [Manuscript comparisons](results/transitions/manuscript_comparisons.csv) | [10](results/figures/Figure_10.pdf) |
| Recall by code and name similarity | [Regional effects](results/similarity/effects.csv), [overall recall](results/similarity/overall_recall.json), [Original minus Aligned](results/similarity/original_aligned.csv) | [11](results/figures/Figure_11.pdf), [12](results/figures/Figure_12.pdf) |

## Population and columns

Of 5,342 candidate clone pairs, 184 failed parsing, six yielded fewer than two methods and two failed UTF-8 decoding. See [failure records](data/analysis_errors.csv) and [population counts](data/population_flow.csv). We paired methods from different accepted positives within each dataset and language to construct the negative class. Each group has as many negatives as positives.

| Dataset | Language | Positive | Negative |
| --- | --- | ---: | ---: |
| femp | java | 1,340 | 1,340 |
| scb | c | 832 | 832 |
| scb | cs | 985 | 985 |
| scb | java | 993 | 993 |
| scb | py | 1,000 | 1,000 |
| Total | | 5,150 | 5,150 |

The 30,900 rows have a unique key of `model, dataset, language, pair_id`. Model IDs are `gemma4`, `qwen3_6` and `gpt-5.6-sol`. Main tables spell out `cs` and `py` as `csharp` and `python`. The `expected` column holds the gold label. For both labels and decisions, `True` means clone and `False` means non-clone. Blank cells mark conditions or donor fields outside the pair’s class.

| Decision column | Condition | Eligible pairs |
| --- | --- | --- |
| `original` | Original names | All |
| `mask` | Mask, using method_0 and method_1 | All |
| `good_name` | Aligned, with names generated from each method’s code | All |
| `semantic_mismatch_name` | Mismatch, with dissimilar names from other methods | All |
| `name_only` | Aligned names without code | All |
| `pair_level_shuffled_good_name` | Cross-Clone-Pair Names | Positive |
| `similar_but_wrong_name` | Clone-to-Nonclone-Pair Names | Negative |

The column `tsed` measures structural code similarity. The columns `cosine` and `original_cosine` measure similarity between the two Aligned or Original name embeddings, respectively. We preserve the stored floating-point values, including Original similarities of 1.0000000000000002. For positive pairs, `donor_pair_id` and `assigned_cosine` identify the source pair and similarity of the transferred names. The [control flow table](data/control_flow.csv) includes the reused Mask and Aligned decisions. Adding its total to the main analysis total would double-count those decisions.

## Statistical checks

The [analysis protocol](data/analysis_protocol.json) describes the main comparisons. The bootstrap resamples pairs within each dataset–language group and keeps the same draw across models and conditions. Models and groups stay fixed. Different pairs may share methods or donor names. The analysis does not cluster those dependencies separately.

- The performance comparisons use 10,000 draws, percentile intervals and two-sided centered bootstrap tests. Each comparison has its own Holm family of 27 tests for three metrics or nine tests for a single metric. The base seeds are 20260630 for the main comparisons and 20260827 for the controls. [controls.py](analysis/controls.py) specifies the offsets for each transfer condition.
- The [transition analysis](analysis/transitions.py) pools eligible counts within each reporting scope. For the paper’s results, use [manuscript_comparisons.csv](results/transitions/manuscript_comparisons.csv). The [reporting code](analysis/reporting.py) applies the eligibility rules and the Monte Carlo precision check described below.
- The [similarity analysis](analysis/similarity.py) uses the 5,150 positive pairs. It recalculates the [bin boundaries](results/similarity/boundaries.json) at full precision and reuses the joint draws for Original versus Aligned. The transition and similarity analyses each use 10,000 draws with base seed 20260913.

The choice of references and correction families was revised after inspecting outcomes. Interpret these comparisons as exploratory.

## How to read the transition results

The [manuscript table](results/transitions/manuscript_comparisons.csv) compares Name-only correct versus Name-only incorrect within each group of Mask decisions. For rows marked `improvement`, the event is correcting a Mask error. For `worsening`, the event is losing a correct Mask decision. To express worsening as retention, subtract each event rate from one and reverse the difference.

All 36 comparisons retain their slots in the Holm adjustment. Eighteen comparisons support statistical inference. Five have an empty observed group, and another twelve have an empty group in at least one bootstrap draw. The script logs each empty group in `build/transitions/group_comparison_errors.jsonl`. One further comparison has a group with no observed corrections. The table leaves inferential fields blank for these 18 descriptive comparisons. The adjustment uses one for those slots internally.

The [original calculation](results/transitions/group_comparisons.csv) remains available for auditing. It predates the reporting rules. For example, the overall negative-pair improvement comparison has 0 corrections out of 12 and 11 out of 35. Resampling the first group always gives zero corrections. The paper reports counts and rates only, so the historical adjusted value of 0.0192 must not be interpreted as evidence of significance.

For each eligible comparison, `tail_count` counts centered bootstrap differences at least as extreme in magnitude as the observed difference. The ratio to 10,000 gives `raw_p`. A zero count does not imply that the underlying probability is zero. The columns `mc_low` and `mc_high` give a two-sided Clopper–Pearson interval for that probability, with noncoverage 0.01 / 36 per comparison. This gives at least 99% simultaneous coverage for Monte Carlo uncertainty. The separate columns `ci_low` and `ci_high` describe the 95% percentile interval for the rate difference.

For a zero count, the paper reports significance only if the Holm-adjusted upper endpoint (`holm_upper`) is below 0.05. For other eligible comparisons, the decision uses `holm_p`. For overall positive-pair improvement, the adjusted upper endpoint is approximately 0.03196. This bound accounts for uncertainty from the finite number of draws. The authors chose this precision check after inspecting the results.
