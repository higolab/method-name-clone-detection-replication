#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
PROMPTS_ROOT="${REPO_ROOT}/experiment/output/prompts"
MODEL_NAME="$(basename "${SCRIPT_DIR}")"
OUTPUT_ROOT="${REPO_ROOT}/experiment/output/inference/${MODEL_NAME}"
ADDITIONAL_OUTPUT_ROOT="${REPO_ROOT}/experiment/output/additional/inference/${MODEL_NAME}"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
INFER_SCRIPT="${SCRIPT_DIR}/infer.py"
QWEN_CUDA_VISIBLE_DEVICES="${QWEN_CUDA_VISIBLE_DEVICES:-0,1}"

usage() {
  printf '%s\n' \
    "Usage: $0 [--force] <experiment/output/prompts subdir | prompts.jsonl | prompt-list.txt>" \
    "" \
    "Examples:" \
    "  $0 clone_detection/scb/java/original" \
    "  $0 experiment/output/prompts/clone_detection/scb/java/mask" \
    "  $0 experiment/output/prompts/jsonl_files.txt" \
    "" \
    "List files contain one JSONL path per line, relative to experiment/output/prompts." \
    "Outputs are written under:" \
    "  ${OUTPUT_ROOT}/<dataset>/<language>/<condition>/<prompt-variant>.jsonl" \
    "  ${OUTPUT_ROOT}/method_naming/<dataset>/<language>/<condition>/good_name.jsonl" \
    "" \
    "Options:" \
    "  --force  Re-run every prompt instead of exact ID-and-prompt resume"
}

absolute_file_path() {
  local candidate="$1"
  local dir
  local base
  dir="$(cd "$(dirname "${candidate}")" && pwd)"
  base="$(basename "${candidate}")"
  printf '%s/%s\n' "${dir}" "${base}"
}

resolve_target() {
  local value="$1"
  local candidate

  if [[ "${value}" = /* ]]; then
    candidate="${value}"
  elif [[ -e "${value}" ]]; then
    candidate="${value}"
  elif [[ -e "${REPO_ROOT}/${value}" ]]; then
    candidate="${REPO_ROOT}/${value}"
  else
    candidate="${PROMPTS_ROOT}/${value}"
  fi

  if [[ -d "${candidate}" ]]; then
    cd "${candidate}" && pwd
  elif [[ -f "${candidate}" ]]; then
    absolute_file_path "${candidate}"
  else
    printf 'target not found: %s\n' "${value}" >&2
    return 1
  fi
}

resolve_prompt_file() {
  local value="$1"
  local candidate

  if [[ "${value}" = /* ]]; then
    candidate="${value}"
  elif [[ -f "${value}" ]]; then
    candidate="${value}"
  elif [[ -f "${REPO_ROOT}/${value}" ]]; then
    candidate="${REPO_ROOT}/${value}"
  else
    candidate="${PROMPTS_ROOT}/${value}"
  fi

  if [[ ! -f "${candidate}" ]]; then
    printf 'prompt JSONL not found: %s\n' "${value}" >&2
    return 1
  fi

  absolute_file_path "${candidate}"
}

ensure_under_prompts_root() {
  local path="$1"
  case "${path}" in
    "${PROMPTS_ROOT}"|"${PROMPTS_ROOT}"/*)
      ;;
    *)
      printf 'path must be under %s: %s\n' "${PROMPTS_ROOT}" "${path}" >&2
      return 1
      ;;
  esac
}

run_prompt_file() {
  local prompt_file="$1"
  local relative_path
  local task
  local resume_task
  local condition
  local output_relative
  local output_root="${OUTPUT_ROOT}"
  local output_file
  local -a runner_args

  ensure_under_prompts_root "${prompt_file}"
  if [[ "$(basename "${prompt_file}")" != "prompts.jsonl" ]]; then
    printf 'expected a prompts.jsonl input: %s\n' "${prompt_file}" >&2
    return 1
  fi

  relative_path="${prompt_file#${PROMPTS_ROOT}/}"
  task="${relative_path%%/*}"
  resume_task="${task}"
  condition="$(basename "$(dirname "${relative_path}")")"
  case "${task}" in
    clone_detection)
      output_relative="${relative_path#*/}"
      output_relative="${output_relative%/prompts.jsonl}/type4_clone_definition_prompt.jsonl"
      ;;
    method_naming)
      output_relative="method_naming/${relative_path#*/}"
      output_relative="${output_relative%/prompts.jsonl}/good_name.jsonl"
      ;;
    additional)
      if [[ "${relative_path}" != additional/*/*/*/prompts.jsonl ]]; then
        printf 'invalid additional prompt path: %s\n' "${relative_path}" >&2
        return 1
      fi
      condition="$(printf '%s' "${relative_path}" | cut -d/ -f2)"
      output_relative="${relative_path#additional/}"
      output_relative="${output_relative%/prompts.jsonl}/type4_clone_definition_prompt.jsonl"
      output_root="${ADDITIONAL_OUTPUT_ROOT}"
      resume_task="clone_detection"
      ;;
    *)
      printf 'unsupported prompt task in path: %s\n' "${relative_path}" >&2
      return 1
      ;;
  esac
  output_file="${output_root}/${output_relative}"
  runner_args=(--jsonl --input "${prompt_file}" --output-root "${output_root}" --output "${output_relative}")
  if [[ "${FORCE}" != "1" ]]; then
    runner_args+=(--resume-task "${resume_task}" --condition "${condition}")
  fi
  printf '[%s] %s -> %s\n' "${MODEL_NAME}" "${relative_path}" "${output_file}"
  CUDA_VISIBLE_DEVICES="${QWEN_CUDA_VISIBLE_DEVICES}" \
    PYTHONPATH="${REPO_ROOT}/experiment/src${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" "${INFER_SCRIPT}" "${runner_args[@]}"
}

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE=1
  shift
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -ne 1 ]]; then
  usage >&2
  exit 1
fi

acquire_lock() {
  if ! command -v flock >/dev/null 2>&1; then
    printf '[%s] flock command not found; cannot guard against concurrent runs\n' "${MODEL_NAME}" >&2
    exit 1
  fi

  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    printf '[%s] another run.sh is already running (lock: %s)\n' "${MODEL_NAME}" "${LOCK_FILE}" >&2
    exit 2
  fi
}

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'Python environment not found: %s\n' "${PYTHON_BIN}" >&2
  printf 'Run %s/setup.sh --install-libs first.\n' "${SCRIPT_DIR}" >&2
  exit 1
fi

case "${QWEN_CUDA_VISIBLE_DEVICES}" in
  "0,1"|"2,3")
    ;;
  *)
    printf 'unsupported Qwen GPU pair: %s (expected 0,1 or 2,3)\n' \
      "${QWEN_CUDA_VISIBLE_DEVICES}" >&2
    exit 1
    ;;
esac
LOCK_FILE="${SCRIPT_DIR}/run.${QWEN_CUDA_VISIBLE_DEVICES//,/-}.lock"

acquire_lock

TARGET="$(resolve_target "$1")"
count=0

if [[ -d "${TARGET}" ]]; then
  ensure_under_prompts_root "${TARGET}"
  while IFS= read -r prompt_file; do
    run_prompt_file "${prompt_file}"
    count=$((count + 1))
  done < <(find "${TARGET}" -type f -name 'prompts.jsonl' | sort)
elif [[ "${TARGET}" == *.jsonl ]]; then
  prompt_file="$(resolve_prompt_file "${TARGET}")"
  run_prompt_file "${prompt_file}"
  count=$((count + 1))
else
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -z "${line}" || "${line:0:1}" == "#" ]] && continue
    prompt_file="$(resolve_prompt_file "${line}")"
    run_prompt_file "${prompt_file}"
    count=$((count + 1))
  done < "${TARGET}"
fi

if [[ ${count} -eq 0 ]]; then
  printf 'no JSONL prompt files found for %s\n' "${TARGET}" >&2
  exit 1
fi

printf 'done: processed %d prompt file(s) under %s\n' "${count}" "${OUTPUT_ROOT}"
