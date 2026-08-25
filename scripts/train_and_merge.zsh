#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

if (( $# < 1 )); then
  echo "Usage: $0 <output-dir> [Hydra overrides ...]" >&2
  exit 2
fi

OUT="$1"
shift

mkdir -p "${OUT}"

python -m flab.pipelines.sft \
  domain=multilingual_nothink_direct \
  output_dir="${OUT}/sft" \
  "$@"

python -m flab.pipelines.merge_peft \
  domain=multilingual_nothink_direct \
  push.model_dir="${OUT}/sft" \
  output_dir="${OUT}/merged"
