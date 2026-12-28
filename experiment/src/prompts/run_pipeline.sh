#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/experiment/.venv/bin/python"
VARIANT_ROOT="experiment/output/dataset_variants"
PROMPT_ROOT="experiment/output/prompts"
DRY_RUN=0

DATASET_GROUPS=(
  "femp java"
  "scb c"
  "scb cs"
  "scb java"
  "scb py"
)

usage() {
  cat <<'EOF'
Usage: run_pipeline.sh [--dry-run] STAGE

Stages:
  method-naming     Generate mask method-naming prompts for five groups.
  clone-detection   Generate four clone-detection conditions for five groups.
EOF
}

die() {
  printf '%s\n' "$*" >&2
  exit 1
}

run_command() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    return
  fi
  "$@"
}

require_directory() {
  [[ -d "$1" ]] || die "required directory does not exist: $1"
}

execute_group() {
  local stage="$1"
  local dataset="$2"
  local language="$3"
  local good_name_dir mismatch_dir output_dir
  good_name_dir="${VARIANT_ROOT}/good_name/${dataset}/${language}"
  mismatch_dir="${VARIANT_ROOT}/semantic_mismatch_name/${dataset}/${language}"

  printf '[%s/%s] %s\n' "${dataset}" "${language}" "${stage}"
  case "${stage}" in
    method-naming)
      output_dir="${PROMPT_ROOT}/method_naming/${dataset}/${language}/mask"
      run_command "${PYTHON_BIN}" -m prompts.run method-naming \
        --dataset "${dataset}" --language "${language}" --condition mask \
        --variant-dir "${VARIANT_ROOT}/mask" --output-dir "${output_dir}" \
        --replace
      ;;
    clone-detection)
      run_command "${PYTHON_BIN}" -m prompts.run clone-detection-batch \
        --dataset "${dataset}" --language "${language}" \
        --variant-root "${VARIANT_ROOT}" \
        --variant original=original \
        --variant mask=mask \
        --variant "good_name=good_name/${dataset}/${language}" \
        --variant "semantic_mismatch_name=semantic_mismatch_name/${dataset}/${language}" \
        --output-root "${PROMPT_ROOT}/clone_detection" --replace
      ;;
  esac
}

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

[[ "$#" -eq 1 ]] || {
  usage >&2
  exit 2
}
STAGE="$1"
case "${STAGE}" in
  method-naming|clone-detection)
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    die "unknown stage: ${STAGE}"
    ;;
esac

cd "${REPO_ROOT}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  [[ -x "${PYTHON_BIN}" ]] || die "experiment Python not found: ${PYTHON_BIN}"
  export PYTHONPATH="${REPO_ROOT}/experiment/src${PYTHONPATH:+:${PYTHONPATH}}"
  case "${STAGE}" in
    method-naming)
      require_directory "${VARIANT_ROOT}/mask"
      ;;
    clone-detection)
      require_directory "${VARIANT_ROOT}/original"
      require_directory "${VARIANT_ROOT}/mask"
      for group in "${DATASET_GROUPS[@]}"; do
        read -r dataset language <<< "${group}"
        require_directory "${VARIANT_ROOT}/good_name/${dataset}/${language}"
        require_directory "${VARIANT_ROOT}/semantic_mismatch_name/${dataset}/${language}"
      done
      ;;
  esac
fi

for group in "${DATASET_GROUPS[@]}"; do
  read -r dataset language <<< "${group}"
  execute_group "${STAGE}" "${dataset}" "${language}"
done
