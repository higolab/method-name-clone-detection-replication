#!/usr/bin/env bash
set -euo pipefail

INSTALL_LIBS=0

usage() {
  echo "Usage: $0 [--install-libs]"
  echo
  echo "Options:"
  echo "  --install-libs  Install packages from requirements.txt."
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --install-libs)
      INSTALL_LIBS=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"

if [ ! -d "${VENV_DIR}" ]; then
  python3 -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"

if [ "${INSTALL_LIBS}" -eq 1 ]; then
  pip install -r "${SCRIPT_DIR}/requirements.txt"
fi
