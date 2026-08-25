"""Merge a PEFT/LoRA checkpoint into the base Qwen model.

Run after QLoRA SFT and before pushing to HuggingFace:

    python -m flab.pipelines.merge_peft \
        domain=multilingual \
        push.model_dir=/scratch/checkpoints/multilingual/sft/qlora_train \
        output_dir=/scratch/checkpoints/multilingual/sft/merged_model

The output directory is a normal Transformers checkpoint suitable for the
existing push/vLLM validation path.
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../../configs", config_name="base")
def main(cfg: DictConfig) -> None:
    from peft import PeftModel

    from flab.shared.chat_template import apply_to_tokenizer
    from flab.shared.model_loading import load_base_model, load_tokenizer
    from flab.shared.paths import assert_safe_output_dir
    from flab.shared.tokenizer import save_tokenizer_with_template

    adapter_dir = Path(cfg.push.model_dir) if cfg.push.get("model_dir") else None
    if adapter_dir is None:
        raise SystemExit("Provide push.model_dir=<adapter checkpoint path>.")
    if not adapter_dir.is_dir():
        raise SystemExit(f"Adapter checkpoint does not exist: {adapter_dir}")

    out_dir = assert_safe_output_dir(cfg.output_dir, purpose="merged checkpoint")
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading base model for merge ...")
    base_model_dir = cfg.push.get("base_model_dir") or None
    model = load_base_model(
        model_id_or_path=base_model_dir,
        dtype=cfg.model.dtype,
        attn_impl=cfg.model.attn_impl,
        gradient_checkpointing=False,
        load_in_4bit=False,
    )

    log.info("Loading PEFT adapter from %s ...", adapter_dir)
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir))

    log.info("Merging adapter into base weights ...")
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)

    tok = load_tokenizer(base_model_dir)
    save_tokenizer_with_template(
        tok,
        out_dir,
        thinking=cfg.domain.thinking_mode,
        boxed_instruction=cfg.domain.get("template_boxed_instruction", False),
    )

    log.info("Merged checkpoint saved to %s", out_dir)


if __name__ == "__main__":
    main()  # pyright: ignore[reportCallIssue]
