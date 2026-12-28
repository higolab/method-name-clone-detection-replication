#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ENV_FILE="${REPO_ROOT}/env/.env"
PYTHON_BIN="${REPO_ROOT}/experiment/.venv/bin/python"
GPT_ADAPTER="${REPO_ROOT}/experiment/src/inference/adapters/closed/gpt-5_6_sol/run.sh"
EMBEDDING_ADAPTER="${REPO_ROOT}/experiment/src/rename/good_name/run_embedding_batch.sh"
MASK_DIR="${REPO_ROOT}/experiment/output/dataset_variants/mask"
EMBEDDING_REQUEST_SIZE="128"
DRY_RUN_EMBEDDING_MODEL="OPENAI_EMBEDDING_MODEL_REQUIRED_AT_EXECUTION"
MISMATCH_SEED="0"
MISMATCH_BOTTOM_FRACTION="0.25"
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
  prepare           Prepare five offline GPT-5.6 Sol Batch inputs.
  submit            Submit five paid GPT-5.6 Sol Batch jobs.
  status            Retrieve status for all five saved Batch IDs.
  download          Download completed Batch outputs and errors.
  merge             Merge downloaded responses into canonical result JSONL.
  apply-good-name   Apply method-naming results to canonical mask records.
  prepare-embeddings   Prepare five isolated Embeddings Batch inputs offline.
  submit-embeddings    Submit five paid /v1/embeddings Batch jobs.
  status-embeddings    Retrieve status for the five saved Embeddings Batch IDs.
  download-embeddings  Download the five Embeddings Batch result files.
  merge-embeddings     Validate results and write canonical name pools.
  select-mismatch   Select semantically distant names with fixed settings.
  apply-mismatch    Apply selected names to canonical mask records.

There is intentionally no all stage. Each experimental boundary is explicit.
EOF
}

die() {
  printf '%s\n' "$*" >&2
  exit 1
}

load_openai_environment() {
  [[ -f "${ENV_FILE}" ]] || die "OpenAI environment file does not exist: ${ENV_FILE}"
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
  [[ -n "${OPENAI_API_KEY:-}" ]] || die "OPENAI_API_KEY is not set in ${ENV_FILE}"
  [[ -n "${OPENAI_MODEL:-}" ]] || die "OPENAI_MODEL is not set in ${ENV_FILE}"
  [[ -n "${OPENAI_EMBEDDING_MODEL:-}" ]] || \
    die "OPENAI_EMBEDDING_MODEL is not set in ${ENV_FILE}"
  EMBEDDING_MODEL="${OPENAI_EMBEDDING_MODEL}"
}

stage_requires_openai_environment() {
  case "$1" in
    submit|status|download|submit-embeddings|status-embeddings|download-embeddings)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

require_offline_stage_model() {
  case "$1" in
    prepare|merge)
      [[ -n "${OPENAI_MODEL:-}" ]] || \
        die "OPENAI_MODEL is required for offline stage: $1"
      ;;
    prepare-embeddings|select-mismatch|apply-mismatch)
      [[ -n "${OPENAI_EMBEDDING_MODEL:-}" ]] || \
        die "OPENAI_EMBEDDING_MODEL is required for offline stage: $1"
      EMBEDDING_MODEL="${OPENAI_EMBEDDING_MODEL}"
      ;;
  esac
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

prompt_path() {
  printf '%s/experiment/output/prompts/method_naming/%s/%s/mask/prompts.jsonl' \
    "${REPO_ROOT}" "$1" "$2"
}

result_path() {
  printf '%s/experiment/output/rename/%s/%s/method_naming/good_name.jsonl' \
    "${REPO_ROOT}" "$1" "$2"
}

work_dir() {
  printf '%s/experiment/src/inference/adapters/closed/gpt-5_6_sol/.batch/method-naming-%s-%s-mask' \
    "${REPO_ROOT}" "$1" "$2"
}

embedding_work_dir() {
  printf '%s/experiment/src/rename/good_name/.batch/embedding-%s-%s' \
    "${REPO_ROOT}" "$1" "$2"
}

good_name_dir() {
  printf '%s/experiment/output/dataset_variants/good_name/%s/%s' \
    "${REPO_ROOT}" "$1" "$2"
}

name_pool_dir() {
  printf '%s/experiment/output/rename/%s/%s/name_pool' "${REPO_ROOT}" "$1" "$2"
}

selection_dir() {
  printf '%s/experiment/output/rename/%s/%s/semantic_mismatch_selection' \
    "${REPO_ROOT}" "$1" "$2"
}

mismatch_dir() {
  printf '%s/experiment/output/dataset_variants/semantic_mismatch_name/%s/%s' \
    "${REPO_ROOT}" "$1" "$2"
}

require_file() {
  [[ -f "$1" ]] || die "required file does not exist: $1"
}

require_directory() {
  [[ -d "$1" ]] || die "required directory does not exist: $1"
}

saved_batch_id() {
  local state_path="$1/batch.json"
  require_file "${state_path}"
  "${PYTHON_BIN}" -c '
import json
import pathlib
import sys
value = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")).get("id")
if not isinstance(value, str) or not value:
    raise SystemExit(f"saved Batch state has no non-empty id: {sys.argv[1]}")
print(value)
' "${state_path}"
}

preflight_group() {
  local stage="$1"
  local dataset="$2"
  local language="$3"
  local prompts results work embedding_work good_names name_pool selection
  prompts="$(prompt_path "${dataset}" "${language}")"
  results="$(result_path "${dataset}" "${language}")"
  work="$(work_dir "${dataset}" "${language}")"
  embedding_work="$(embedding_work_dir "${dataset}" "${language}")"
  good_names="$(good_name_dir "${dataset}" "${language}")"
  name_pool="$(name_pool_dir "${dataset}" "${language}")"
  selection="$(selection_dir "${dataset}" "${language}")"

  case "${stage}" in
    prepare)
      require_file "${prompts}"
      ;;
    submit)
      require_file "${work}/input.jsonl"
      require_file "${work}/manifest.jsonl"
      require_file "${work}/prepared.json"
      ;;
    status|download)
      require_file "${work}/batch.json"
      ;;
    merge)
      require_file "${prompts}"
      require_file "${work}/input.jsonl"
      require_file "${work}/manifest.jsonl"
      require_file "${work}/prepared.json"
      require_file "${work}/batch.json"
      ;;
    apply-good-name)
      require_file "${results}"
      require_file "${MASK_DIR}/manifest.json"
      ;;
    prepare-embeddings)
      require_file "${good_names}/manifest.json"
      ;;
    submit-embeddings)
      require_file "${embedding_work}/input.jsonl"
      require_file "${embedding_work}/manifest.jsonl"
      require_file "${embedding_work}/prepared.json"
      [[ ! -e "${embedding_work}/batch.json" ]] || \
        die "Embedding Batch state already exists: ${embedding_work}/batch.json"
      ;;
    status-embeddings|download-embeddings)
      require_file "${embedding_work}/batch.json"
      ;;
    merge-embeddings)
      require_file "${embedding_work}/batch.json"
      require_file "${embedding_work}/prepared.json"
      ;;
    select-mismatch)
      require_file "${name_pool}/manifest.json"
      ;;
    apply-mismatch)
      require_file "${selection}/manifest.json"
      require_file "${MASK_DIR}/manifest.json"
      ;;
  esac
}

execute_group() {
  local stage="$1"
  local dataset="$2"
  local language="$3"
  local prompts results work embedding_work good_names name_pool selection mismatch batch_id embedding_command
  prompts="$(prompt_path "${dataset}" "${language}")"
  results="$(result_path "${dataset}" "${language}")"
  work="$(work_dir "${dataset}" "${language}")"
  embedding_work="$(embedding_work_dir "${dataset}" "${language}")"
  good_names="$(good_name_dir "${dataset}" "${language}")"
  name_pool="$(name_pool_dir "${dataset}" "${language}")"
  selection="$(selection_dir "${dataset}" "${language}")"
  mismatch="$(mismatch_dir "${dataset}" "${language}")"
  printf '[%s/%s] %s\n' "${dataset}" "${language}" "${stage}"

  case "${stage}" in
    prepare)
      run_command "${GPT_ADAPTER}" prepare \
        --prompts "${prompts}" --destination "${results}" \
        --condition mask --work-dir "${work}"
      ;;
    submit)
      run_command "${GPT_ADAPTER}" submit --work-dir "${work}"
      ;;
    status|download)
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        batch_id="BATCH_ID_FROM_${work}/batch.json"
      else
        batch_id="$(saved_batch_id "${work}")"
      fi
      run_command "${GPT_ADAPTER}" "${stage}" \
        --batch-id "${batch_id}" --work-dir "${work}"
      ;;
    merge)
      run_command mkdir -p "$(dirname "${results}")"
      run_command "${GPT_ADAPTER}" merge \
        --prompts "${prompts}" --destination "${results}" --work-dir "${work}"
      ;;
    apply-good-name)
      run_command "${PYTHON_BIN}" -m rename.good_name.run \
        --dataset "${dataset}" --language "${language}" \
        --mask-dir "${MASK_DIR}" --results "${results}" \
        --output-dir "${good_names}" --replace
      ;;
    prepare-embeddings)
      run_command "${EMBEDDING_ADAPTER}" prepare \
        --dataset "${dataset}" --language "${language}" \
        --embedding-model "${EMBEDDING_MODEL}" \
        --good-name-dir "${good_names}" --output-dir "${name_pool}" \
        --work-dir "${embedding_work}" --request-size "${EMBEDDING_REQUEST_SIZE}"
      ;;
    submit-embeddings|status-embeddings|download-embeddings|merge-embeddings)
      embedding_command="${stage%-embeddings}"
      run_command "${EMBEDDING_ADAPTER}" "${embedding_command}" \
        --work-dir "${embedding_work}"
      ;;
    select-mismatch)
      run_command "${PYTHON_BIN}" -m rename.semantic_mismatch_name.run select \
        --dataset "${dataset}" --language "${language}" \
        --embedding-model "${EMBEDDING_MODEL}" \
        --name-pool-dir "${name_pool}" --output-dir "${selection}" \
        --seed "${MISMATCH_SEED}" \
        --bottom-fraction "${MISMATCH_BOTTOM_FRACTION}" --replace
      ;;
    apply-mismatch)
      run_command "${PYTHON_BIN}" -m rename.semantic_mismatch_name.run apply \
        --dataset "${dataset}" --language "${language}" \
        --embedding-model "${EMBEDDING_MODEL}" \
        --mask-dir "${MASK_DIR}" --selection-dir "${selection}" \
        --output-dir "${mismatch}" --replace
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
  prepare|submit|status|download|merge|apply-good-name|select-mismatch|apply-mismatch|\
  prepare-embeddings|submit-embeddings|status-embeddings|download-embeddings|merge-embeddings)
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    die "unknown stage: ${STAGE}"
    ;;
esac

if [[ "${DRY_RUN}" -eq 1 ]]; then
  EMBEDDING_MODEL="${OPENAI_EMBEDDING_MODEL:-${DRY_RUN_EMBEDDING_MODEL}}"
elif stage_requires_openai_environment "${STAGE}"; then
  load_openai_environment
else
  require_offline_stage_model "${STAGE}"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  [[ -x "${PYTHON_BIN}" ]] || die "experiment Python not found: ${PYTHON_BIN}"
  [[ -x "${GPT_ADAPTER}" ]] || die "GPT-5.6 Sol adapter not executable: ${GPT_ADAPTER}"
  export PYTHONPATH="${REPO_ROOT}/experiment/src${PYTHONPATH:+:${PYTHONPATH}}"
  for group in "${DATASET_GROUPS[@]}"; do
    read -r dataset language <<< "${group}"
    preflight_group "${STAGE}" "${dataset}" "${language}"
  done
fi

FAILED_GROUPS=()
for group in "${DATASET_GROUPS[@]}"; do
  read -r dataset language <<< "${group}"
  if [[ "${STAGE}" == "merge" || "${STAGE}" == "merge-embeddings" ]]; then
    if ! execute_group "${STAGE}" "${dataset}" "${language}"; then
      FAILED_GROUPS+=("${dataset}/${language}")
    fi
  else
    execute_group "${STAGE}" "${dataset}" "${language}"
  fi
done

if [[ "${#FAILED_GROUPS[@]}" -gt 0 ]]; then
  printf 'merge failed for: %s\n' "${FAILED_GROUPS[*]}" >&2
  exit 1
fi
