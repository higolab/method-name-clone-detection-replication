#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/experiment/.venv/bin/python"
VARIANT_ROOT="${REPO_ROOT}/experiment/output/dataset_variants/good_name"
OUTPUT_ROOT="${REPO_ROOT}/experiment/output/prompts/additional"
SEED="${SEED:-20260827}"

replace=()
if [[ "${1:-}" == "--replace" ]]; then
  replace=(--replace)
  shift
fi
if [[ $# -ne 0 ]]; then
  printf 'Usage: %s [--replace]\n' "$0" >&2
  exit 2
fi

groups=("femp java" "scb c" "scb cs" "scb java" "scb py")
experiments=("name_only" "pair_level_shuffled_good_name" "similar_but_wrong_name")
for group in "${groups[@]}"; do
  read -r dataset language <<<"${group}"
  for experiment in "${experiments[@]}"; do
    PYTHONPATH="${REPO_ROOT}/experiment/src" "${PYTHON_BIN}" -m additional_experiments.run \
      --experiment "${experiment}" \
      --dataset "${dataset}" \
      --language "${language}" \
      --good-name-dir "${VARIANT_ROOT}/${dataset}/${language}" \
      --output-dir "${OUTPUT_ROOT}/${experiment}/${dataset}/${language}" \
      --seed "${SEED}" ${replace[@]+"${replace[@]}"}
  done
done
