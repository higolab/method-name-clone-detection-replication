#!/usr/bin/env bash
set -euo pipefail

INSTALL_LIBS=0

usage() {
  echo "Usage: $0 [--install-libs]"
  echo
  echo "Options:"
  echo "  --install-libs  Install packages from requirements.txt and the pinned PyTorch runtime."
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
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate

if [ "$INSTALL_LIBS" -eq 1 ]; then
  pip install \
    torch==2.11.0+cu126 \
    torchvision==0.26.0+cu126 \
    torchaudio==2.11.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126
  pip install -r requirements.txt
fi
