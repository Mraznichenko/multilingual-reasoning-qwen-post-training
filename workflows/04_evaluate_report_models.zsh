#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

ROOT="${ROOT:-/scratch/checkpoints/multilingual/m3-reproduction}"
GIT_REF="${GIT_REF:-main}"

typeset -A MODELS
MODELS[selected]="${SELECTED_MODEL:-${ROOT}/selected/merged}"
MODELS[interpolated]="${INTERPOLATED_MODEL:-${ROOT}/interpolated/a050/merged}"
MODELS[weighted-qlora]="${WEIGHTED_MODEL:-${ROOT}/weighted-qlora/merged}"
MODELS[bf16-lora]="${BF16_MODEL:-${ROOT}/bf16-lora/merged}"

for tag model in ${(kv)MODELS}; do
  CMD="scripts/evaluate_checkpoint.zsh ${model} ${ROOT}/report-eval/${tag}"
  PRIORITY="${PRIORITY:-high}" \
    ./docker/submit_train.sh "multilingual-eval-${tag}" "${CMD}" "${GIT_REF}"
done
