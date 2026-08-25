#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

ROOT="${ROOT:-/scratch/checkpoints/multilingual/m3-reproduction}"
BASE_MODEL="${BASE_MODEL:-${ROOT}/selected/merged}"
TARGET_MODEL="${TARGET_MODEL:-${ROOT}/copy/merged}"
ALPHAS="${ALPHAS:-0.50}"
GIT_REF="${GIT_REF:-main}"

CMD="scripts/interpolate_checkpoints.zsh \
${BASE_MODEL} \
${TARGET_MODEL} \
${ROOT}/interpolated \
${ALPHAS}"

GPUS=0 PRIORITY="${PRIORITY:-high}" \
  ./docker/submit_train.sh multilingual-interpolate "${CMD}" "${GIT_REF}"
