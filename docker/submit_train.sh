#!/bin/bash
# CS-552 — submit a NON-INTERACTIVE RCP training job.
#
# Runs a command instead of opening an interactive session. Use this for SFT,
# eval-with-vLLM, checkpoint interpolation, or Hugging Face push jobs.
#
# Usage:
#   ./submit_train.sh <suffix> "<command>" [git-ref]
#
# `git-ref` is any branch name, tag, or commit SHA; the pod will check it out.
# If omitted, defaults to the M3 `main` branch (override with the env var
# GIT_REF for another reproducible revision).
#
# Examples:
#   ./submit_train.sh sft "python -m flab.pipelines.sft domain=math"
#   ./submit_train.sh sft "python -m flab.pipelines.sft domain=math" feature/new-data
#   ./submit_train.sh sft "python -m flab.pipelines.sft domain=math" a1b2c3d
#
# Code is shipped via git, not copied. Before submitting:
#   1. `git push` the ref you want to train on.
#   2. Export GITHUB_TOKEN (a PAT with repo:read scope) in your shell.
# The pod clones (or fetches + hard-resets) the chosen ref into a fresh
# /scratch/runs/<job-name> worktree on every submit.

set -euo pipefail

# GASPAR (your EPFL username) and GROUP (your team, e.g. g07) must be exported
# in your shell — see README "Cluster setup" for one-time setup.
GASPAR="${GASPAR:-}"
GROUP="${GROUP:-}"

if [[ -z "${GASPAR}" ]]; then
    echo "ERROR: GASPAR env var not set. Export your EPFL Gaspar username, e.g.:" >&2
    echo "  export GASPAR=jdoe" >&2
    exit 1
fi
if [[ -z "${GROUP}" ]]; then
    echo "ERROR: GROUP env var not set. Export your team number, e.g.:" >&2
    echo "  export GROUP=g07" >&2
    exit 1
fi

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <suffix> \"<command>\" [git-ref]" >&2
    echo "Example: $0 sft \"python -m flab.pipelines.sft domain=math\"" >&2
    echo "Example: $0 sft \"python -m flab.pipelines.sft domain=math\" feature/new-data" >&2
    exit 1
fi

SUFFIX="$1"
CMD="$2"
CLI_REF="${3:-}"  # optional: branch / tag / SHA
GPUS="${GPUS:-1}"
NODE="${NODE:-a100-40g}"
JOB_NAME="cs552-${GASPAR}-${GROUP}-${SUFFIX}-$(date +%H%M%S)"
PROJECT="course-cs-552-${GASPAR}"
IMAGE="${IMAGE:-ayushkumartarun/course-cs-552-standard:v1}"
PRIORITY="${PRIORITY:-}"
PREEMPTIBILITY="${PREEMPTIBILITY:-}"
# Per-job checkout dir so concurrent submits from different teammates don't
# race on the same working tree. JOB_NAME already contains a timestamp.
REPO_DIR="${REPO_DIR:-/scratch/runs/${JOB_NAME}}"
PACKAGE_SUBDIR="${PACKAGE_SUBDIR:-code/multilingual}"

SCRATCH_PVC="course-cs-552-scratch-${GROUP}"
SHARED_RO_PVC="course-cs-552-shared-ro"
SHARED_RW_PVC="course-cs-552-shared-rw"

HF_TOKEN="${HF_TOKEN:-}"
WANDB_API_KEY="${WANDB_API_KEY:-}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
FLAB_GIT_PUBLIC="${FLAB_GIT_PUBLIC:-}"
FLAB_ALLOW_SHARED_OUTPUT="${FLAB_ALLOW_SHARED_OUTPUT:-}"
PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
PIP_RETRIES="${PIP_RETRIES:-10}"

if [[ "${FLAB_ALLOW_SHARED_OUTPUT}" != "1" && "${CMD}" =~ output_dir=/shared($|[[:space:]]) ]]; then
    echo "ERROR: refusing to submit a job that writes output_dir under /shared." >&2
    echo "Use /scratch/checkpoints/... for persistent group checkpoints." >&2
    echo "If you intentionally want shared storage, export FLAB_ALLOW_SHARED_OUTPUT=1." >&2
    exit 1
fi

# Detect the canonical M3 repository and the ref to deploy. The pod will
# `git fetch && reset --hard` to this ref, so commit + push before submitting.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GIT_REMOTE="${GIT_REMOTE:-origin}"
REPO_URL="$(git -C "${REPO_ROOT}" remote get-url "${GIT_REMOTE}" 2>/dev/null || echo '')"
# Normalize git@github.com:org/repo.git -> https://github.com/org/repo.git
case "${REPO_URL}" in
  git@github.com:*) REPO_URL="https://github.com/${REPO_URL#git@github.com:}" ;;
esac
# Resolve ref precedence: CLI arg > GIT_REF env > M3 main.
GIT_REF="${CLI_REF:-${GIT_REF:-main}}"

if [[ -z "${REPO_URL}" ]]; then
    echo "ERROR: could not detect git remote '${GIT_REMOTE}'. Run from inside a clone." >&2
    exit 1
fi
if [[ -z "${GITHUB_TOKEN}" && "${FLAB_GIT_PUBLIC}" != "1" ]]; then
    echo "ERROR: GITHUB_TOKEN env var not set." >&2
    echo "Create a fine-grained PAT (repo: read) at https://github.com/settings/tokens" >&2
    echo "and export it (e.g. in ~/.zshrc): export GITHUB_TOKEN=ghp_..." >&2
    echo "For public-read training/eval only, export FLAB_GIT_PUBLIC=1." >&2
    exit 1
fi

# Resolve the ref locally to a SHA (try as remote branch first, then as raw
# ref/tag/SHA). Used only for the warning + display below.
REMOTE_SHA="$(git -C "${REPO_ROOT}" rev-parse "${GIT_REMOTE}/${GIT_REF}" 2>/dev/null \
              || git -C "${REPO_ROOT}" rev-parse "${GIT_REF}" 2>/dev/null \
              || echo unknown)"
LOCAL_SHA="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
CUR_BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '')"

# Only warn when the user is asking to train *their current branch* but has
# unpushed commits — that's the surprising case. SHAs / tags / explicit other
# branches are intentional.
if [[ "${GIT_REF}" == "${CUR_BRANCH}" && "${LOCAL_SHA}" != "${REMOTE_SHA}" ]]; then
    echo ""
    echo "WARNING: local ${CUR_BRANCH} differs from origin/${GIT_REF}."
    echo "  local : ${LOCAL_SHA}"
    echo "  remote: ${REMOTE_SHA}"
    echo "  The pod will run the *remote* version. Push first if that's not what you want."
    echo ""
fi

echo ">>> Submitting ${JOB_NAME} (${GPUS} GPU(s))"
echo ">>> Remote: ${GIT_REMOTE}"
echo ">>> Repo:   ${REPO_URL} @ ${GIT_REF} (${REMOTE_SHA:0:8})"
echo ">>> Package subdir: ${PACKAGE_SUBDIR}"
echo ">>> CMD:    ${CMD}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo ">>> DRY_RUN=1; no Run:ai job submitted."
    exit 0
fi

SCHEDULING_ARGS=()
if [[ -n "${PRIORITY}" ]]; then
    SCHEDULING_ARGS+=(--priority "${PRIORITY}")
fi
if [[ -n "${PREEMPTIBILITY}" ]]; then
    if [[ "${PREEMPTIBILITY}" == "preemptible" ]]; then
        # The CS-552 cluster accepts the legacy boolean flag but rejects the
        # newer `--preemptibility preemptible` form.
        SCHEDULING_ARGS+=(--preemptible)
    else
        SCHEDULING_ARGS+=(--preemptibility "${PREEMPTIBILITY}")
    fi
fi

runai submit \
  --name "${JOB_NAME}" \
  -p "${PROJECT}" \
  --image "${IMAGE}" \
  --gpu "${GPUS}" \
  --large-shm \
  --node-pools "${NODE}" \
  ${SCHEDULING_ARGS[@]+"${SCHEDULING_ARGS[@]}"} \
  --working-dir /scratch \
  --environment HF_HOME=/scratch/hf_cache \
  --environment HF_HUB_ENABLE_HF_TRANSFER=1 \
  --environment HF_TOKEN="${HF_TOKEN}" \
  --environment WANDB_API_KEY="${WANDB_API_KEY}" \
  --environment WANDB_DIR=/scratch/wandb \
  --environment FLAB_SCRATCH=/scratch \
  --environment FLAB_ALLOW_SHARED_OUTPUT="${FLAB_ALLOW_SHARED_OUTPUT}" \
  --environment PYTHONPATH="${REPO_DIR}/${PACKAGE_SUBDIR}/src" \
  --environment PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT}" \
  --environment PIP_RETRIES="${PIP_RETRIES}" \
  --environment GITHUB_TOKEN="${GITHUB_TOKEN}" \
  --environment FLAB_GIT_PUBLIC="${FLAB_GIT_PUBLIC}" \
  --environment GIT_REPO_URL="${REPO_URL}" \
  --environment GIT_REF="${GIT_REF}" \
  --environment PACKAGE_SUBDIR="${PACKAGE_SUBDIR}" \
  --existing-pvc "claimname=${SCRATCH_PVC},path=/scratch" \
  --existing-pvc "claimname=${SHARED_RO_PVC},path=/shared-ro" \
  --existing-pvc "claimname=${SHARED_RW_PVC},path=/shared-rw" \
  --command -- /bin/bash -lc "
    set -euo pipefail
    mkdir -p /scratch/hf_cache /scratch/wandb /scratch/checkpoints /scratch/runs
    ln -sf \$(command -v python3) /usr/local/bin/python || true

    # Embed the token in the clone URL. We avoid the credential.helper
    # approach because the runai v1 CLI mis-parses single quotes in the
    # --command payload (it splits them into separate argv elements,
    # which truncates the script and crashes bash under set -e).
    git config --global advice.detachedHead false
    git config --global --add safe.directory \"*\"
    if [ \"\${FLAB_GIT_PUBLIC:-}\" = \"1\" ] && [ -z \"\${GITHUB_TOKEN:-}\" ]; then
        AUTH_URL=\"\${GIT_REPO_URL}\"
    else
        AUTH_URL=\"https://x-access-token:\${GITHUB_TOKEN}@\${GIT_REPO_URL#https://}\"
    fi

    if [ ! -d \"${REPO_DIR}/.git\" ]; then
        echo \">>> Cloning \${GIT_REPO_URL} into ${REPO_DIR}\"
        git clone \"\$AUTH_URL\" \"${REPO_DIR}\"
    fi
    git -C \"${REPO_DIR}\" remote set-url origin \"\$AUTH_URL\"
    echo \">>> Checking out ref: \${GIT_REF}\"
    git -C \"${REPO_DIR}\" fetch --prune --tags origin
    if git -C \"${REPO_DIR}\" show-ref --verify --quiet \"refs/remotes/origin/\${GIT_REF}\"; then
        TARGET=\"origin/\${GIT_REF}\"
    else
        TARGET=\"\${GIT_REF}\"
    fi
    git -C \"${REPO_DIR}\" reset --hard \"\$TARGET\"
    git -C \"${REPO_DIR}\" clean -fd
    echo \">>> Now at:\" \$(git -C \"${REPO_DIR}\" rev-parse --short HEAD)

    if [ ! -f \"${REPO_DIR}/\${PACKAGE_SUBDIR}/pyproject.toml\" ]; then
        echo \"ERROR: expected Python package at ${REPO_DIR}/\${PACKAGE_SUBDIR}\" >&2
        find \"${REPO_DIR}\" -maxdepth 3 -name pyproject.toml -print >&2
        exit 1
    fi
    cd \"${REPO_DIR}/\${PACKAGE_SUBDIR}\"
    # Keep the editable install lightweight, but still honor the one runtime
    # override the project genuinely needs on the stock course image.
    pip install -e . --no-deps -q
    pip install -q \"bitsandbytes>=0.49.2\"
    ${CMD}
  "

cat <<EOF

>>> Job submitted: ${JOB_NAME}

Watch start:    runai describe job ${JOB_NAME} -p ${PROJECT}
Stream logs:    runai job logs -f ${JOB_NAME} -p ${PROJECT}
Shell in pod:   runai bash ${JOB_NAME} -p ${PROJECT}
Stop the job:   runai delete job ${JOB_NAME} -p ${PROJECT}

WHEN YOU'RE DONE: \`runai delete job ${JOB_NAME} -p ${PROJECT}\`.
EOF
