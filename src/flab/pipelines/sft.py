"""Hydra entry point for SFT.

Run:
    python -m flab.pipelines.sft domain=math data=nemotron_math training=sft

Composable: swap `domain=...` to pick which `data_prep` to call, `training=...`
to switch SFT vs (later) other recipes, `data=...` for per-dataset overrides.
"""

from __future__ import annotations

from collections import Counter
import importlib
import importlib.util
import inspect
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def _bitsandbytes_usable() -> bool:
    """Return whether bitsandbytes can be imported without CUDA setup failure."""
    if importlib.util.find_spec("bitsandbytes") is None:
        return False
    try:
        import bitsandbytes  # noqa: F401
    except Exception as exc:
        log.warning("bitsandbytes is installed but unusable: %s", exc)
        return False
    return True


def _dispatch_data_prep(cfg: DictConfig, tok) -> list:
    """Call `flab.domains.<domain>.data_prep.<fn>(**cfg.data.kwargs)`.

    Domain registers its loader name in cfg.data.loader; cfg.data.kwargs are
    forwarded as keyword arguments.
    """
    domain = cfg.domain.name
    module = importlib.import_module(f"flab.domains.{domain}.data_prep")
    loader_name = cfg.data.loader
    loader = getattr(module, loader_name)
    kwargs = OmegaConf.to_container(cfg.data.kwargs, resolve=True) or {}
    if "tok" in loader.__code__.co_varnames:
        kwargs.setdefault("tok", tok)
    rows = loader(**kwargs)
    log.info("Loaded %d rows from %s.%s", len(rows), domain, loader_name)
    return rows


def _to_trl_dataset(
    rows,
    tok,
    *,
    system: str | None = None,
    assistant_only_loss: bool = False,
    max_length: int = 4096,
    sampler_weights: list[float] | None = None,
):
    """Render rows into chat-formatted strings for TRL's SFTTrainer."""
    from datasets import Dataset

    from flab.shared.dataset import render_inference_prompt, render_sft_text

    if sampler_weights is not None and len(sampler_weights) != len(rows):
        raise ValueError(
            "sampler_weights length must match input rows before tokenization: "
            f"{len(sampler_weights)} != {len(rows)}"
        )

    texts = render_sft_text(rows, tok, system=system)
    if assistant_only_loss:
        features = []
        kept_sampler_weights: list[float] | None = (
            [] if sampler_weights is not None else None
        )
        skipped_sources: Counter[str] = Counter()
        for idx, (row, text) in enumerate(zip(rows, texts)):
            prompt_text = render_inference_prompt(row, tok, system=system)
            prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
            input_ids = tok.encode(text, add_special_tokens=False)
            if input_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    "SFT render bug: inference prompt is not a prefix of the "
                    "training text. Refusing to train on misaligned labels."
                )
            input_ids = input_ids[:max_length]
            prompt_len = min(len(prompt_ids), len(input_ids))
            labels = [-100] * prompt_len + input_ids[prompt_len:]
            if all(label == -100 for label in labels):
                skipped_sources[str(row.meta.get("source", "unknown"))] += 1
                continue
            features.append({
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            })
            if kept_sampler_weights is not None:
                kept_sampler_weights.append(sampler_weights[idx])

        if skipped_sources:
            skipped_total = sum(skipped_sources.values())
            source_summary = ", ".join(
                f"{source}={count}"
                for source, count in skipped_sources.most_common(5)
            )
            log.warning(
                "Skipped %d SFT examples with no assistant tokens after truncation "
                "at max_length=%d. Top sources: %s",
                skipped_total,
                max_length,
                source_summary,
            )
        if not features:
            raise ValueError(
                "All SFT examples lost their assistant tokens after truncation. "
                "Increase training.max_seq_length or lower the data token budget."
            )

        dataset = Dataset.from_dict({
            "input_ids": [feature["input_ids"] for feature in features],
            "attention_mask": [feature["attention_mask"] for feature in features],
            "labels": [feature["labels"] for feature in features],
        })
        if sampler_weights is not None:
            return dataset, kept_sampler_weights
        return dataset

    dataset = Dataset.from_dict({"text": texts})
    if sampler_weights is not None:
        return dataset, sampler_weights
    return dataset


def _language_sampler_weights(rows) -> list[float]:
    """Equalize sampling probability across languages."""
    languages = [
        str(row.meta.get("language") or row.meta.get("lang") or "unknown")
        for row in rows
    ]
    counts = Counter(languages)
    return [1.0 / counts[language] for language in languages]


def _training_system_prompt(domain_cfg: DictConfig) -> str | None:
    """Return the SFT system prompt, preserving the historical default."""
    from flab.shared.chat_template import BOXED_SYSTEM_INSTRUCTION

    if domain_cfg.get("train_user_only", False):
        return None
    if "system_instruction" in domain_cfg:
        return domain_cfg.get("system_instruction")
    return BOXED_SYSTEM_INSTRUCTION


def _assistant_only_loss(training_cfg: DictConfig) -> bool:
    """Whether to mask prompt tokens and learn only assistant answer tokens."""
    return bool(training_cfg.get("assistant_only_loss", True))


class _CausalLMLabelCollator:
    """Pad pre-tokenized CausalLM features while preserving masked labels."""

    def __init__(self, tok) -> None:
        self.pad_token_id = tok.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tok.eos_token_id
        if self.pad_token_id is None:
            raise ValueError("Tokenizer needs pad_token_id or eos_token_id for SFT.")

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(feature["input_ids"]) for feature in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            batch["input_ids"].append(
                feature["input_ids"] + [self.pad_token_id] * pad_len
            )
            batch["attention_mask"].append(feature["attention_mask"] + [0] * pad_len)
            batch["labels"].append(feature["labels"] + [-100] * pad_len)

        return {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in batch.items()
        }


class _WeightedSamplerMixin:
    """Trainer mixin for row-level weighted replacement sampling."""

    def __init__(self, *args, sampler_weights: list[float] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._sampler_weights = sampler_weights

    def _get_train_sampler(self, train_dataset=None):
        if self._sampler_weights is None:
            try:
                return super()._get_train_sampler(train_dataset)
            except TypeError:
                return super()._get_train_sampler()

        import torch
        from torch.utils.data import WeightedRandomSampler

        dataset = train_dataset if train_dataset is not None else self.train_dataset
        if dataset is not None and len(dataset) != len(self._sampler_weights):
            raise ValueError(
                "sampler_weights length does not match train dataset length: "
                f"{len(self._sampler_weights)} != {len(dataset)}"
            )

        generator = torch.Generator()
        generator.manual_seed(int(self.args.seed))
        return WeightedRandomSampler(
            weights=torch.tensor(self._sampler_weights, dtype=torch.double),
            num_samples=len(self._sampler_weights),
            replacement=True,
            generator=generator,
        )


def _to_sft_args(training_cfg: DictConfig, output_dir: str) -> Any:
    """Translate the Hydra training config into TRL SFTConfig (or HF TrainingArguments)."""
    import os

    from trl import SFTConfig

    deepspeed_cfg = training_cfg.get("deepspeed") or None
    # DeepSpeed needs a distributed launcher (torchrun / deepspeed CLI) to set
    # WORLD_SIZE / LOCAL_RANK. When the script is run as plain `python -m ...`
    # on a single GPU, DeepSpeed falls back to MPI discovery and crashes on
    # missing mpi4py. Auto-drop the config in that case so smoke runs work.
    launched_distributed = "WORLD_SIZE" in os.environ and "LOCAL_RANK" in os.environ
    if deepspeed_cfg is not None and not launched_distributed:
        log.warning(
            "Disabling DeepSpeed: WORLD_SIZE/LOCAL_RANK not set (not launched "
            "via torchrun/deepspeed). Use `deepspeed --num_gpus=N` or "
            "`torchrun --nproc_per_node=N` to re-enable.",
        )
        deepspeed_cfg = None

    kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": training_cfg.epochs,
        "max_steps": training_cfg.get("max_steps", -1),
        "per_device_train_batch_size": training_cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": training_cfg.gradient_accumulation_steps,
        "learning_rate": training_cfg.learning_rate,
        "warmup_ratio": training_cfg.warmup_ratio,
        "lr_scheduler_type": training_cfg.lr_scheduler_type,
        "max_grad_norm": training_cfg.get("max_grad_norm", 1.0),
        "optim": training_cfg.get("optim", "adamw_torch"),
        "gradient_checkpointing": training_cfg.gradient_checkpointing,
        "bf16": training_cfg.bf16,
        "logging_steps": training_cfg.logging_steps,
        "save_steps": training_cfg.save_steps,
        "save_total_limit": training_cfg.save_total_limit,
        "max_length": training_cfg.get("max_seq_length", 4096),
        "deepspeed": deepspeed_cfg,
        "report_to": training_cfg.get("report_to", "wandb"),
        "dataset_text_field": "text",
        "packing": False,
        "remove_unused_columns": False,
    }
    if _assistant_only_loss(training_cfg):
        # Labels are already masked by `_to_trl_dataset`; skip any TRL text
        # preparation when the installed version exposes the escape hatch.
        sig = inspect.signature(SFTConfig)
        if "dataset_kwargs" in sig.parameters:
            kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}

    return SFTConfig(**kwargs)


def _to_peft_config(training_cfg: DictConfig) -> Any | None:
    """Build a LoRA config when QLoRA/PEFT is enabled."""
    peft_enabled = training_cfg.get("peft", training_cfg.get("qlora", False))
    if not peft_enabled:
        return None
    if training_cfg.get("qlora", False) and not _bitsandbytes_usable():
        log.warning(
            "Disabling PEFT/LoRA because qlora=true but bitsandbytes is not usable "
            "in this environment. Smoke training will proceed as non-QLoRA."
        )
        return None
    from peft import LoraConfig

    return LoraConfig(
        r=training_cfg.get("lora_r", 16),
        lora_alpha=training_cfg.get("lora_alpha", 32),
        lora_dropout=training_cfg.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(training_cfg.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )),
    )


def _post_train_commands(cfg: DictConfig, out_dir: Path) -> tuple[Path, list[list[str]]]:
    """Build optional merge/eval subprocesses for a just-finished SFT run."""
    post_cfg = cfg.get("post_train") or {}
    if not post_cfg.get("enabled", False):
        return out_dir, []

    model_dir = out_dir
    commands: list[list[str]] = []
    post_domain = post_cfg.get("domain_override") or cfg.domain.name
    if post_cfg.get("merge_adapter", False):
        merged_output_dir = post_cfg.get("merged_output_dir")
        model_dir = (
            Path(merged_output_dir)
            if merged_output_dir
            else out_dir.with_name(f"{out_dir.name}_merged")
        )
        commands.append([
            sys.executable,
            "-m",
            "flab.pipelines.merge_peft",
            f"domain={post_domain}",
            f"push.model_dir={out_dir}",
            f"output_dir={model_dir}",
        ])
        training_cfg = cfg.get("training") or {}
        base_model_dir = training_cfg.get("base_model_dir") or None
        if base_model_dir:
            commands[-1].append(f"push.base_model_dir={base_model_dir}")

    for eval_cfg in post_cfg.get("evals") or []:
        eval_name = eval_cfg["name"]
        eval_domain = eval_cfg.get("domain") or post_domain
        eval_out_dir = out_dir / "post_train_eval" / eval_name
        commands.append([
            sys.executable,
            "-m",
            "flab.pipelines.eval_local",
            f"domain={eval_domain}",
            f"data={eval_cfg['data']}",
            "eval.rows_source=data",
            f"eval.n={post_cfg.get('eval_n', 1)}",
            f"eval.temperature={post_cfg.get('eval_temperature', 0)}",
            f"eval.max_tokens={post_cfg.get('eval_max_tokens', 4096)}",
            f"eval.model_dir={model_dir}",
            f"output_dir={eval_out_dir}",
        ])

    return model_dir, commands


def _run_post_train(cfg: DictConfig, out_dir: Path) -> None:
    """Run optional merge/eval subprocesses after releasing training memory."""
    model_dir, commands = _post_train_commands(cfg, out_dir)
    if not commands:
        return
    log.info("Running post-train pipeline; eval model dir will be %s", model_dir)
    for command in commands:
        log.info("Post-train command: %s", " ".join(str(part) for part in command))
        subprocess.run(command, check=True)


@hydra.main(version_base=None, config_path="../../../configs", config_name="base")
def main(cfg: DictConfig) -> None:
    log.info("config:\n%s", OmegaConf.to_yaml(cfg))

    from flab.shared.chat_template import apply_to_tokenizer
    from flab.shared.model_loading import load_base_model, load_tokenizer
    from flab.shared.paths import assert_safe_output_dir, ensure_runtime_dirs
    from flab.shared.repro import finish_wandb, init_wandb, set_seed, wandb_run_name
    from flab.shared.tokenizer import save_tokenizer_with_template

    out_dir = assert_safe_output_dir(cfg.output_dir, purpose="SFT checkpoint")
    ensure_runtime_dirs()
    set_seed(cfg.seed)
    init_wandb(cfg, run_name=wandb_run_name(cfg.domain.name, cfg.training.recipe))

    base_model_dir = cfg.training.get("base_model_dir") or None
    tok = load_tokenizer(base_model_dir)
    apply_to_tokenizer(
        tok,
        thinking=cfg.domain.thinking_mode,
        boxed_instruction=cfg.domain.get("template_boxed_instruction", False),
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = _dispatch_data_prep(cfg, tok)
    weighted_sampler = cfg.training.get("weighted_sampler", "none")
    sampler_weights: list[float] | None = None
    if weighted_sampler == "language":
        sampler_weights = _language_sampler_weights(rows)
        log.info("Using language-balanced weighted sampler.")
    elif weighted_sampler not in {None, "none"}:
        raise ValueError(f"Unsupported training.weighted_sampler={weighted_sampler!r}")

    assistant_only_loss = _assistant_only_loss(cfg.training)
    train_ds_result = _to_trl_dataset(
        rows,
        tok,
        system=_training_system_prompt(cfg.domain),
        assistant_only_loss=assistant_only_loss,
        max_length=cfg.training.get("max_seq_length", 4096),
        sampler_weights=sampler_weights,
    )
    if sampler_weights is not None:
        train_ds, sampler_weights = train_ds_result
    else:
        train_ds = train_ds_result

    model = load_base_model(
        model_id_or_path=base_model_dir,
        dtype=cfg.model.dtype,
        attn_impl=cfg.model.attn_impl,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        load_in_4bit=cfg.training.get("qlora", False),
    )
    peft_config = _to_peft_config(cfg.training)
    adapter_model_dir = cfg.training.get("adapter_model_dir")
    if adapter_model_dir:
        from peft import PeftModel

        log.info("Continuing PEFT adapter training from %s", adapter_model_dir)
        model = PeftModel.from_pretrained(
            model,
            adapter_model_dir,
            is_trainable=True,
        )
        peft_config = None

    out_dir.mkdir(parents=True, exist_ok=True)

    from trl import SFTTrainer

    class WeightedSFTTrainer(_WeightedSamplerMixin, SFTTrainer):
        pass

    trainer_cls = WeightedSFTTrainer if sampler_weights is not None else SFTTrainer
    trainer_kwargs = {
        "model": model,
        "processing_class": tok,
        "train_dataset": train_ds,
        "args": _to_sft_args(cfg.training, str(out_dir)),
        "peft_config": peft_config,
        "data_collator": _CausalLMLabelCollator(tok) if assistant_only_loss else None,
    }
    if sampler_weights is not None:
        trainer_kwargs["sampler_weights"] = sampler_weights
    trainer = trainer_cls(**trainer_kwargs)
    trainer.train()
    trainer.save_model(str(out_dir))
    save_tokenizer_with_template(
        tok,
        out_dir,
        thinking=cfg.domain.thinking_mode,
        boxed_instruction=cfg.domain.get("template_boxed_instruction", False),
    )
    log.info("Saved checkpoint to %s", out_dir)

    # Local validation gate. Off by default — vLLM load is expensive.
    if cfg.get("validate_after_train", False):
        from flab.shared.hf_push import validate_checkpoint
        validate_checkpoint(
            out_dir,
            expected_thinking=cfg.domain.thinking_mode,
            vllm_check=cfg.get("vllm_validate", True),
        )
        log.info("Checkpoint validation passed.")

    finish_wandb()

    # Post-train merge/eval uses fresh subprocesses so vLLM never shares GPU
    # memory with the just-finished Trainer process.
    del trainer
    del model
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    _run_post_train(cfg, out_dir)


if __name__ == "__main__":
    main()  # pyright: ignore[reportCallIssue]
