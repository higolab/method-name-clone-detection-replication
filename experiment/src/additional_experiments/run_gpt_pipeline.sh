#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ENV_FILE="${REPO_ROOT}/env/.env"
ADAPTER_DIR="${REPO_ROOT}/experiment/src/inference/adapters/closed/gpt-5_6_sol"
ADAPTER="${ADAPTER_DIR}/run.sh"
PYTHON_BIN="${ADAPTER_DIR}/.venv/bin/python"
DRY_RUN=0

DATASET_GROUPS=(
  "femp java"
  "scb c"
  "scb cs"
  "scb java"
  "scb py"
)
EXPERIMENTS=(
  "name_only"
  "pair_level_shuffled_good_name"
  "similar_but_wrong_name"
)

usage() {
  printf '%s\n' \
    "Usage: run_gpt_pipeline.sh [--dry-run] STAGE" \
    "" \
    "Stages:" \
    "  prepare   Prepare 15 offline GPT Batch inputs." \
    "  submit    Submit paid Batch jobs for non-empty prepared inputs." \
    "  status    Retrieve status for saved Batch IDs." \
    "  download  Download completed Batch outputs and errors." \
    "  merge     Merge responses into canonical additional JSONL." \
    "" \
    "There is intentionally no all stage."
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
  printf '%s/experiment/output/prompts/additional/%s/%s/%s/prompts.jsonl' \
    "${REPO_ROOT}" "$1" "$2" "$3"
}

result_path() {
  printf '%s/experiment/output/additional/inference/gpt-5_6_sol/%s/%s/%s/type4_clone_definition_prompt.jsonl' \
    "${REPO_ROOT}" "$1" "$2" "$3"
}

work_dir() {
  printf '%s/.batch/additional-%s-%s-%s' \
    "${ADAPTER_DIR}" "$1" "$2" "$3"
}

require_file() {
  [[ -f "$1" ]] || die "required file does not exist: $1"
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

preflight_target() {
  local stage="$1"
  local experiment="$2"
  local dataset="$3"
  local language="$4"
  local prompts work
  prompts="$(prompt_path "${experiment}" "${dataset}" "${language}")"
  work="$(work_dir "${experiment}" "${dataset}" "${language}")"

  case "${stage}" in
    prepare)
      require_file "${prompts}"
      ;;
    submit)
      require_file "${work}/input.jsonl"
      require_file "${work}/manifest.jsonl"
      require_file "${work}/prepared.json"
      if [[ -s "${work}/input.jsonl" && -e "${work}/batch.json" ]]; then
        die "Batch state already exists: ${work}/batch.json"
      fi
      ;;
    status|download)
      require_file "${work}/input.jsonl"
      if [[ -s "${work}/input.jsonl" ]]; then
        require_file "${work}/batch.json"
      fi
      ;;
    merge)
      require_file "${prompts}"
      require_file "${work}/input.jsonl"
      require_file "${work}/manifest.jsonl"
      require_file "${work}/prepared.json"
      if [[ -s "${work}/manifest.jsonl" ]]; then
        require_file "${work}/batch.json"
      fi
      ;;
  esac
}

execute_target() {
  local stage="$1"
  local experiment="$2"
  local dataset="$3"
  local language="$4"
  local prompts results work batch_id
  prompts="$(prompt_path "${experiment}" "${dataset}" "${language}")"
  results="$(result_path "${experiment}" "${dataset}" "${language}")"
  work="$(work_dir "${experiment}" "${dataset}" "${language}")"
  printf '[%s/%s/%s] %s\n' "${experiment}" "${dataset}" "${language}" "${stage}"

  case "${stage}" in
    prepare)
      run_command "${ADAPTER}" prepare \
        --prompts "${prompts}" --destination "${results}" \
        --condition "${experiment}" --work-dir "${work}"
      ;;
    submit)
      if [[ "${DRY_RUN}" -eq 0 && ! -s "${work}/input.jsonl" ]]; then
        printf '[%s/%s/%s] submit skipped: no pending requests\n' \
          "${experiment}" "${dataset}" "${language}"
        return
      fi
      run_command "${ADAPTER}" submit --work-dir "${work}"
      ;;
    status|download)
      if [[ "${DRY_RUN}" -eq 0 && ! -s "${work}/input.jsonl" ]]; then
        printf '[%s/%s/%s] %s skipped: no submitted Batch required\n' \
          "${experiment}" "${dataset}" "${language}" "${stage}"
        return
      fi
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        batch_id="BATCH_ID_FROM_${work}/batch.json"
      else
        batch_id="$(saved_batch_id "${work}")"
      fi
      run_command "${ADAPTER}" "${stage}" \
        --batch-id "${batch_id}" --work-dir "${work}"
      ;;
    merge)
      run_command mkdir -p "$(dirname "${results}")"
      run_command "${ADAPTER}" merge \
        --prompts "${prompts}" --destination "${results}" --work-dir "${work}"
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
  prepare|submit|status|download|merge)
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    die "unknown stage: ${STAGE}"
    ;;
esac

if [[ "${DRY_RUN}" -eq 0 ]]; then
  load_openai_environment
  [[ -x "${PYTHON_BIN}" ]] || die "GPT adapter Python not found: ${PYTHON_BIN}"
  [[ -x "${ADAPTER}" ]] || die "GPT adapter not executable: ${ADAPTER}"
  for experiment in "${EXPERIMENTS[@]}"; do
    for group in "${DATASET_GROUPS[@]}"; do
      read -r dataset language <<< "${group}"
      preflight_target "${STAGE}" "${experiment}" "${dataset}" "${language}"
    done
  done
fi

FAILED_TARGETS=()
for experiment in "${EXPERIMENTS[@]}"; do
  for group in "${DATASET_GROUPS[@]}"; do
    read -r dataset language <<< "${group}"
    if [[ "${STAGE}" == "merge" ]]; then
      if ! execute_target "${STAGE}" "${experiment}" "${dataset}" "${language}"; then
        FAILED_TARGETS+=("${experiment}/${dataset}/${language}")
      fi
    else
      execute_target "${STAGE}" "${experiment}" "${dataset}" "${language}"
    fi
  done
done

if [[ "${#FAILED_TARGETS[@]}" -gt 0 ]]; then
  printf 'merge failed for: %s\n' "${FAILED_TARGETS[*]}" >&2
  exit 1
fi
