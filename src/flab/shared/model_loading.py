"""Qwen3-1.7B base model + tokenizer loading.

The CI fixes the starting model at `Qwen/Qwen3-1.7B`. On the RCP pod the model
is preloaded under `/shared-ro/models/Qwen3-1.7B` — try the local path first to
skip the ~3.5 GB download. Falls back to the HF hub (cached under HF_HOME =
/scratch/hf_cache).
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .paths import SHARED_RO_MODELS

if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN3_HF_ID: str = "Qwen/Qwen3-1.7B"
QWEN3_LOCAL: Path = SHARED_RO_MODELS / "Qwen3-1.7B"
log = logging.getLogger(__name__)


def resolve_base_path() -> str:
    """Return the pod-local Qwen3-1.7B dir if it exists, else the HF hub id."""
    if QWEN3_LOCAL.is_dir() and (QWEN3_LOCAL / "config.json").is_file():
        return str(QWEN3_LOCAL)
    return QWEN3_HF_ID


def load_tokenizer(model_id_or_path: str | None = None) -> "AutoTokenizer":
    """Load the Qwen3 tokenizer. Does NOT modify the chat template — call
    `flab.shared.chat_template.apply_to_tokenizer` afterwards if you want to
    force thinking mode.
    """
    from transformers import AutoTokenizer

    path = model_id_or_path or resolve_base_path()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    return tok


def load_base_model(
    *,
    model_id_or_path: str | None = None,
    dtype: Any = None,
    attn_impl: str = "flash_attention_2",
    gradient_checkpointing: bool = True,
    load_in_4bit: bool = False,
) -> "AutoModelForCausalLM":
    """Load Qwen3-1.7B for full bf16 fine-tuning or QLoRA.

    Uses Flash Attention 2 (in the course Docker image) and enables gradient
    checkpointing — both required to fit long contexts on A100 40GB.
    """
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if dtype is None:
        dtype = torch.bfloat16  # pyright: ignore[reportPrivateImportUsage]

    path = model_id_or_path or resolve_base_path()
    quantization_config = None
    if load_in_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            log.warning(
                "QLoRA 4-bit loading requested, but bitsandbytes is not installed. "
                "Continuing without 4-bit quantization; PEFT/LoRA can still run."
            )
        else:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            quantization_config=quantization_config,
            trust_remote_code=False,
        )
    except ImportError as exc:
        if quantization_config is None or "bitsandbytes" not in str(exc).casefold():
            raise
        log.warning(
            "4-bit quantized loading failed because bitsandbytes is unavailable "
            "or incompatible. Retrying without quantization.",
        )
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            quantization_config=None,
            trust_remote_code=False,
        )
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    return model
