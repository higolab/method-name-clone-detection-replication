#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'GPT-5.6 Sol virtual environment not found: %s\n' "${PYTHON_BIN}" >&2
  printf 'Run %s/setup.sh --install-libs first.\n' "${SCRIPT_DIR}" >&2
  exit 1
fi

PYTHONPATH="${REPO_ROOT}/experiment/src${PYTHONPATH:+:${PYTHONPATH}}" \
  exec "${PYTHON_BIN}" "${SCRIPT_DIR}/batch_cli.py" "$@"
