#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

ROOT="${ROOT:-/scratch/checkpoints/multilingual/m3-reproduction}"
GIT_REF="${GIT_REF:-main}"

CMD="scripts/train_and_merge.zsh ${ROOT}/selected \
data=multilingual_success_recipe_sft \
training=multilingual_selected_qlora \
seed=42 \
data.kwargs.seed=0"

PRIORITY="${PRIORITY:-high}" \
  ./docker/submit_train.sh multilingual-selected "${CMD}" "${GIT_REF}"
