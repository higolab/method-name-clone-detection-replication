#!/usr/bin/env bash
# Prepare prompts only. No API clients, weights or credentials required.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage from repository root: experiment/rebuild.sh DATABASE SCB_ZIP" >&2
  exit 2
fi
py=experiment/.venv/bin/python
if [[ -e experiment/output || -e build/naming_projection || -e build/sources ]]; then
  echo "Use a clean checkout to avoid overwriting work." >&2
  exit 1
fi
"$py" experiment/prepare_sources.py "$1" "$2"
"$py" -m dataset_variants.run mask
experiment/src/prompts/run_pipeline.sh method-naming
"$py" experiment/replay.py apply
experiment/src/prompts/run_pipeline.sh clone-detection
experiment/src/additional_experiments/run_pipeline.sh
"$py" experiment/replay.py verify
