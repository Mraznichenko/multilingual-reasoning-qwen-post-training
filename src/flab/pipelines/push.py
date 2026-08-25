"""Hydra entry point: validate a checkpoint and push to HuggingFace Hub.

Run:
    python -m flab.pipelines.push \\
        push.model_dir=/scratch/checkpoints/math/sft/<run_id> \\
        hf_push.enabled=true \\
        hf_push.repo=cs-552-2026-flab/math_model
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../../configs", config_name="base")
def main(cfg: DictConfig) -> None:
    from flab.shared.hf_push import push_to_hub, validate_checkpoint

    model_dir = Path(cfg.push.model_dir) if cfg.push.get("model_dir") else None
    if model_dir is None:
        raise SystemExit("Provide push.model_dir=<path> on the CLI.")
    if not cfg.hf_push.enabled:
        raise SystemExit("Refusing to push: set hf_push.enabled=true.")

    repo_id = cfg.hf_push.get("repo") or _default_repo(cfg)

    log.info("Validating checkpoint at %s ...", model_dir)
    validate_checkpoint(
        model_dir,
        expected_thinking=cfg.domain.thinking_mode,
        vllm_check=cfg.hf_push.get("vllm_validate", True),
        max_model_len=cfg.model.max_model_len,
    )

    log.info("Pushing %s -> %s ...", model_dir, repo_id)
    url = push_to_hub(
        model_dir,
        repo_id,
        private=cfg.hf_push.get("private", False),
        commit_message=cfg.hf_push.get("commit_message")
        or f"flab {cfg.domain.name}/{cfg.training.recipe} {cfg.run_id}",
    )
    log.info("Pushed: %s", url)


def _default_repo(cfg: DictConfig) -> str:
    org = cfg.hf_push.org
    return f"{org}/{cfg.domain.name}_model"


if __name__ == "__main__":
    main()  # pyright: ignore[reportCallIssue]
