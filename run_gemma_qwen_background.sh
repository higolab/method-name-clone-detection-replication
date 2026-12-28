#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
adapter_root="${repo_root}/experiment/src/inference/adapters/oss"
qwen_gpu_pairs=("0,1" "2,3")

run_one() {
  local model="$1"
  local target="$2"
  local adapter_dir="${adapter_root}/${model}"
  {
    printf '[launcher] start model=%s target=%s\n' "${model}" "${target}"
    cd "${adapter_dir}"
    ./run.sh "${repo_root}/experiment/output/prompts/${target}"
    printf '[launcher] done model=%s target=%s\n' "${model}" "${target}"
  } >>"${adapter_dir}/nohup.out" 2>&1
}

run_qwen_file() {
  local gpu_pair="$1"
  local prompt_file="$2"
  local adapter_dir="${adapter_root}/qwen3_6"
  local log_suffix="${gpu_pair//,/-}"

  {
    printf '[launcher] start model=qwen3_6 gpu_pair=%s prompt=%s\n' \
      "${gpu_pair}" "${prompt_file}"
    cd "${adapter_dir}"
    QWEN_CUDA_VISIBLE_DEVICES="${gpu_pair}" ./run.sh "${prompt_file}"
    printf '[launcher] done model=qwen3_6 gpu_pair=%s prompt=%s\n' \
      "${gpu_pair}" "${prompt_file}"
  } >>"${adapter_dir}/nohup.${log_suffix}.out" 2>&1
}

run_qwen_queue() {
  local target="$1"
  local target_dir="${repo_root}/experiment/output/prompts/${target}"
  local next_index=0
  local failed=0
  local completed_pid=""
  local slot_index pid
  local -a prompt_files active_pids
  local -a slot_pids=("" "")
  local -A pid_to_slot=()

  mapfile -t prompt_files < <(find "${target_dir}" -type f -name prompts.jsonl | sort)
  if [[ ${#prompt_files[@]} -eq 0 ]]; then
    printf 'no Qwen prompt files found under %s\n' "${target_dir}" >&2
    return 1
  fi

  while [[ ${next_index} -lt ${#prompt_files[@]} || ${#pid_to_slot[@]} -gt 0 ]]; do
    if [[ ${failed} -eq 0 ]]; then
      for slot_index in "${!qwen_gpu_pairs[@]}"; do
        if [[ -z "${slot_pids[${slot_index}]}" && \
              ${next_index} -lt ${#prompt_files[@]} ]]; then
          run_qwen_file \
            "${qwen_gpu_pairs[${slot_index}]}" \
            "${prompt_files[${next_index}]}" &
          pid=$!
          slot_pids[${slot_index}]="${pid}"
          pid_to_slot[${pid}]="${slot_index}"
          next_index=$((next_index + 1))
        fi
      done
    fi

    if [[ ${#pid_to_slot[@]} -eq 0 ]]; then
      break
    fi
    active_pids=("${!pid_to_slot[@]}")
    completed_pid=""
    if ! wait -n -p completed_pid "${active_pids[@]}"; then
      failed=1
    fi
    if [[ -z "${completed_pid}" || -z "${pid_to_slot[${completed_pid}]+present}" ]]; then
      printf 'failed to identify completed Qwen worker\n' >&2
      return 1
    fi
    slot_index="${pid_to_slot[${completed_pid}]}"
    unset 'pid_to_slot['"${completed_pid}"']'
    slot_pids[${slot_index}]=""
  done

  [[ ${failed} -eq 0 ]]
}

run_qwen_queue clone_detection
run_one gemma4 clone_detection
run_qwen_queue additional
run_one gemma4 additional
