#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/experiment/.venv/bin/python"

[[ -x "${PYTHON_BIN}" ]] || {
  printf 'experiment Python not found: %s\n' "${PYTHON_BIN}" >&2
  exit 1
}

export PYTHONPATH="${REPO_ROOT}/experiment/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m rename.good_name.embedding_batch_cli "$@"
