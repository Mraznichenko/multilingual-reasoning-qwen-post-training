#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

ROOT="${ROOT:-/scratch/checkpoints/multilingual/m3-reproduction}"
GIT_REF="${GIT_REF:-main}"

function submit_variant {
  local tag="$1"
  shift
  local overrides="$*"
  local cmd="scripts/train_and_merge.zsh ${ROOT}/${tag} ${overrides}"

  PRIORITY="${PRIORITY:-high}" \
    ./docker/submit_train.sh "multilingual-${tag}" "${cmd}" "${GIT_REF}"
}

# Nearby 7k-step copy used as the interpolation target.
submit_variant copy \
  data=multilingual_copy_sft \
  training=multilingual_selected_qlora \
  seed=42

# Reported 3k-step data-weighting ablation.
submit_variant weighted-qlora \
  data=multilingual_weighted_ablation_sft \
  training=multilingual_ablation_s3k \
  seed=42

# Reported 3k-step full-precision LoRA ablation.
submit_variant bf16-lora \
  data=multilingual_success_recipe_sft \
  training=multilingual_ablation_s3k \
  training.peft=true \
  training.qlora=false \
  seed=42 \
  data.kwargs.seed=0
