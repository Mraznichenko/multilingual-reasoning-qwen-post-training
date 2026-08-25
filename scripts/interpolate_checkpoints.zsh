#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

if (( $# < 4 )); then
  echo "Usage: $0 <base-model> <target-model> <output-root> <alpha> [alpha ...]" >&2
  exit 2
fi

BASE_MODEL="$1"
TARGET_MODEL="$2"
OUT_ROOT="$3"
shift 3

for alpha in "$@"; do
  tag="a${alpha//./}"

  python scripts/interpolate_hf_checkpoints.py \
    --base "${BASE_MODEL}" \
    --target "${TARGET_MODEL}" \
    --alpha "${alpha}" \
    --output "${OUT_ROOT}/${tag}/merged" \
    --overwrite
done
