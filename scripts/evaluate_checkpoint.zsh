#!/usr/bin/env zsh
set -euo pipefail
setopt interactive_comments

if (( $# != 2 )); then
  echo "Usage: $0 <merged-model-dir> <output-dir>" >&2
  exit 2
fi

MODEL="$1"
OUT="$2"
DATA="${OUT}/data"
VARIANTS="${VARIANTS:-3}"
SHUFFLE_SEED="${SHUFFLE_SEED:-2601}"

test -f "${MODEL}/config.json"
mkdir -p "${DATA}" "${OUT}/eval"

function eval_data_config {
  local name="$1"
  local config="$2"

  python -m flab.pipelines.eval_local \
    domain=multilingual_nothink_direct \
    data="${config}" \
    eval.rows_source=data \
    eval.n=1 \
    eval.temperature=0 \
    eval.top_p=1.0 \
    eval.max_tokens=1024 \
    eval.max_model_len=4096 \
    eval.model_dir="${MODEL}" \
    output_dir="${OUT}/eval/${name}"
}

function eval_jsonl {
  local name="$1"

  python -m flab.pipelines.eval_local \
    domain=multilingual_nothink_direct \
    data=multilingual_jsonl_eval \
    data.kwargs.path="${DATA}/${name}.jsonl" \
    eval.rows_source=data \
    eval.n=1 \
    eval.temperature=0 \
    eval.top_p=1.0 \
    eval.max_tokens=1024 \
    eval.max_model_len=4096 \
    eval.model_dir="${MODEL}" \
    output_dir="${OUT}/eval/${name}"
}

# Global-MMLU uses a held-out development split. The shuffled config performs
# one deterministic option permutation per example.
eval_data_config global_mmlu global_mmlu_eval
eval_data_config global_mmlu_shuffled global_mmlu_shuffled_eval

# Materialize ProX and INCLUDE once, then generate three independent shuffled
# variants per example for the controlled report comparison.
for split config in prox mmlu_prox_eval include include_eval; do
  python scripts/write_multilingual_eval_jsonl.py \
    --data-config "${config}" \
    --output "${DATA}/${split}.jsonl"

  python scripts/build_multilingual_shuffled_eval.py \
    --input "${DATA}/${split}.jsonl" \
    --output "${DATA}/${split}_shuffled.jsonl" \
    --stats-output "${DATA}/${split}_shuffled.stats.json" \
    --variants "${VARIANTS}" \
    --seed "${SHUFFLE_SEED}"
done

for split in prox prox_shuffled include include_shuffled; do
  eval_jsonl "${split}"
done

echo "=== multilingual evaluation summary ==="
for split in global_mmlu global_mmlu_shuffled prox prox_shuffled include include_shuffled; do
  printf "%-24s " "${split}"
  python -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("metrics", {}).get("pass@1", "missing"))' \
    "${OUT}/eval/${split}/eval_local.json"
done
