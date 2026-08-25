# Multilingual Reproducibility Package

This directory contains the complete runnable code for the multilingual
individual model in the CS-552 M3 submission. The selected method is a
no-thinking, boxed-answer QLoRA adaptation of Qwen3-1.7B. The package also
contains the report ablations, checkpoint interpolation, deterministic
evaluation, and validated Hugging Face push workflow.

All commands below must be run from `code/multilingual`.

## Reproduction Map

| Paper component | Reproduction entry point |
| --- | --- |
| Selected no-thinking QLoRA | `workflows/01_train_selected.zsh` |
| Copy, weighted-Q-LoRA, and BF16-LoRA variants | `workflows/02_train_report_variants.zsh` |
| Weight-space interpolation | `workflows/03_build_interpolation.zsh` |
| Controlled report evaluation | `workflows/04_evaluate_report_models.zsh` |
| Validated Hugging Face push | `workflows/05_push_checkpoint.zsh` |

The workflows submit non-interactive jobs to the CS-552 Run:ai project. They
default to the M3 `main` branch and write persistent outputs below:

```text
/scratch/checkpoints/multilingual/m3-reproduction
```

Override `ROOT`, `GIT_REF`, `PRIORITY`, or individual model paths through
environment variables. Before submitting jobs, export the cluster identity and
credentials expected by `docker/submit_train.sh`:

```bash
export GASPAR=<epfl-username>
export GROUP=g07
export GITHUB_TOKEN=<github-read-token>
export HF_TOKEN=<hugging-face-token>
```

Use `DRY_RUN=1` to inspect any workflow's resolved repository, revision, and
command without submitting a Run:ai job.

## Selected Training Recipe

The selected model uses:

- Qwen3-1.7B with visible reasoning disabled;
- assistant-only cross-entropy on boxed answer letters;
- rank-64 QLoRA on attention and MLP projections;
- INCLUDE, Global-MMLU, culturally sensitive Global-MMLU, and English MMLU;
- variable answer counts from 2 to 20;
- 7,000 optimization steps, batch size 4, gradient accumulation 8, and cosine
  learning-rate decay from `1e-4`.

Submit the exact selected recipe:

```bash
./workflows/01_train_selected.zsh
```

For a local or already provisioned GPU environment, the same pipeline can be
run without Run:ai:

```bash
./scripts/train_and_merge.zsh \
  /scratch/checkpoints/multilingual/m3-reproduction/selected \
  data=multilingual_success_recipe_sft \
  training=multilingual_selected_qlora
```

## Evaluation

Training and evaluation are separate jobs so the 7,000-step run can finish and
persist its merged checkpoint before spending GPU time on validation.
`scripts/evaluate_checkpoint.zsh MODEL OUT_DIR` evaluates a merged checkpoint
with deterministic boxed-answer pass@1. It runs:

- Global-MMLU development data and its shuffled-option counterpart;
- MMLU-ProX test data;
- INCLUDE validation data;
- three independently shuffled variants of every ProX and INCLUDE example.

The report comparison uses Global-MMLU and INCLUDE, and deliberately excludes
MMLU-ProX and the tiny local course split from final model selection.
MMLU-ProX is retained as an early-development diagnostic because optimizing it
transferred poorly. Shuffled options are used to expose answer-position
shortcuts. The exact reported values and their provenance are recorded in
`RESULTS.md`.

```bash
./scripts/evaluate_checkpoint.zsh /path/to/merged /path/to/eval-output
```

## Interpolation And Push

The interpolation workflow combines the selected and copy checkpoints in
weight space. It defaults to the report's `alpha=0.50`; an alpha sweep can be
requested explicitly:

```bash
ALPHAS="0.15 0.25 0.35 0.50" ./workflows/03_build_interpolation.zsh
```

To push a chosen merged checkpoint, use one GPU because the push pipeline
performs mandatory vLLM validation before uploading:

```bash
MODEL=/scratch/path/to/merged ./workflows/05_push_checkpoint.zsh
```

## Layout

```text
configs/       Hydra model, data, domain, and training configurations
docker/        CS-552 Run:ai submission helper
scripts/       Reusable in-job training, evaluation, and interpolation tools
src/flab/      Data preparation and training/evaluation pipelines
workflows/     Numbered end-to-end reproduction launchers
```

Intermediate checkpoints, generated datasets, credentials, reports, and
cluster logs are intentionally excluded. The datasets are loaded from their
public Hugging Face repositories by the data preparation code.
