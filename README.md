# Method-Name Effects in LLM-Based Type-4 Clone Detection

Reproduce the paper’s results from 185,400 saved decisions across 10,300 method pairs, three models and seven naming conditions.

## Reproduce the results

Run from the repository root with Python 3.14.6. No GPU, API key or benchmark download is required.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/test_snapshot.py
.venv/bin/python analysis/verify_measurements.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python analysis/reproduce.py
```

A successful run verifies 18 files byte for byte. See `build/run.json` for the list.

[Results by research question](analysis/results.md#reading-the-results) · [Four-pair demo](experiment/README.md#try-four-pairs) · [Rebuild prompts](experiment/rebuild.md) · [Run models](experiment/inference.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| [data/](data/) | Study inputs, name assignments, measurements and preprocessing records |
| [experiment/](experiment/README.md) | Data preparation, prompt generation and inference |
| [predictions/](predictions/decisions.csv) | Saved decisions and labels for each model and pair |
| [analysis/](analysis/) | Statistical analysis and verification scripts |
| [results/](results/) | Reference tables and [archived figures](results/figures/) |
| `experiment/output/` | Locally generated datasets, prompts and model responses |
| `build/` | Local downloads, examples, recomputed tables and verification logs |
