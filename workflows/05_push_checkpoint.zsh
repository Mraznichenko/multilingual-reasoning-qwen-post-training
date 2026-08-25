#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

ROOT="${ROOT:-/scratch/checkpoints/multilingual/m3-reproduction}"
MODEL="${MODEL:-${ROOT}/selected/merged}"
REPO="${REPO:-cs-552-2026-flab/multilingual_model}"
GIT_REF="${GIT_REF:-main}"

CMD="python -m flab.pipelines.push \
domain=multilingual_nothink_direct \
push.model_dir=${MODEL} \
hf_push.enabled=true \
hf_push.repo=${REPO} \
hf_push.commit_message=multilingual-no-thinking-qlora"

# The push pipeline performs mandatory vLLM validation, so it needs one GPU.
GPUS=1 PRIORITY="${PRIORITY:-high}" \
  ./docker/submit_train.sh multilingual-push "${CMD}" "${GIT_REF}"
