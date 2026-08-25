"""Hydra entry point for local evaluation.

Runs vLLM inference on `validation_samples/<domain>.jsonl` and scores with the
same logic the nightly CI uses.

Run:
    python -m flab.pipelines.eval_local \\
        eval.model_dir=/scratch/checkpoints/math/sft/<run_id> \\
        domain=math
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def _dispatch_data_prep(cfg: DictConfig, tok) -> list:
    """Call the active domain data loader for dataset-backed evaluation."""
    domain = cfg.domain.name
    module = importlib.import_module(f"flab.domains.{domain}.data_prep")
    loader = getattr(module, cfg.data.loader)
    kwargs = OmegaConf.to_container(cfg.data.kwargs, resolve=True) or {}
    if "tok" in loader.__code__.co_varnames:
        kwargs.setdefault("tok", tok)
    rows = loader(**kwargs)
    log.info("Loaded %d eval rows from %s.%s", len(rows), domain, cfg.data.loader)
    return rows


@hydra.main(version_base=None, config_path="../../../configs", config_name="base")
def main(cfg: DictConfig) -> None:
    from flab.shared.eval_runner import run_local_eval
    from flab.shared.model_loading import load_tokenizer
    from flab.shared.paths import VALIDATION_SAMPLES_DIR
    from flab.shared.vllm_inference import GenCfg

    model_dir = cfg.eval.model_dir
    if not model_dir:
        raise SystemExit("Provide eval.model_dir=<path> on the CLI.")

    tok = load_tokenizer(model_dir)
    if cfg.eval.get("force_domain_template", False):
        from flab.shared.chat_template import apply_to_tokenizer

        apply_to_tokenizer(
            tok,
            thinking=cfg.domain.thinking_mode,
            boxed_instruction=cfg.domain.get("template_boxed_instruction", False),
        )

    gen_cfg = GenCfg(
        n=cfg.eval.n,
        temperature=cfg.eval.temperature,
        top_p=cfg.eval.top_p,
        max_tokens=cfg.eval.max_tokens,
        seed=cfg.seed,
    )

    rows_source = cfg.eval.get("rows_source", "samples")
    if rows_source not in {"samples", "data"}:
        raise SystemExit("eval.rows_source must be either 'samples' or 'data'.")
    rows = _dispatch_data_prep(cfg, tok) if rows_source == "data" else None
    samples_dir = Path(cfg.eval.get("samples_dir") or VALIDATION_SAMPLES_DIR)

    out_path = Path(cfg.output_dir) / "eval_local.json" if cfg.output_dir else None
    system_prompt = cfg.eval.get("system_prompt")
    if cfg.eval.get("use_domain_system_prompt", False):
        system_prompt = cfg.domain.get("system_instruction")

    result = run_local_eval(
        model_dir,
        domain=cfg.domain.name,
        tok=tok,
        samples_dir=samples_dir,
        rows=rows,
        gen_cfg=gen_cfg,
        max_model_len=cfg.eval.max_model_len,
        out_path=out_path,
        system_prompt=system_prompt,
        method=cfg.eval.get("method"),
    )

    # Print just the summary line, similar to evaluate.score CLI.
    metrics = result["metrics"]
    parts = [f"{k}={v:.4f}" for k, v in metrics.items()]
    log.info(
        "%s (n_problems=%d, n=%d, method=%s)",
        ", ".join(parts),
        result["n_problems"],
        result["n_completions"],
        result["benchmark_method"],
    )
    if out_path:
        log.info("Wrote detailed results to %s", out_path)
        if result.get("generations_path"):
            log.info("Wrote raw generations to %s", result["generations_path"])


if __name__ == "__main__":
    main()  # pyright: ignore[reportCallIssue]
