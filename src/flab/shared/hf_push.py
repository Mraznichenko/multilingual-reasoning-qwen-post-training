"""Local-side gate that catches CI checkpoint-validation failures 24h early.

Every checkpoint we push to HF must satisfy the CI's requirements:
  - `config.json` present (so transformers can identify the architecture)
  - `generation_config.json` present (CI applies its temperature/top_p)
  - tokenizer with a `chat_template` (CI calls `apply_chat_template`)
  - vLLM can instantiate `LLM(model=path, max_model_len=4096)`
  - the chat template renders the expected thinking-mode opener

Run `validate_checkpoint(path)` before `push_to_hub(...)`. The vLLM load
check is expensive — guard it behind `vllm_check=True` (default).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .chat_template import (
    render_smoke,
    verify_template_thinking_setting,
    verify_thinking_mode,
)


class CheckpointValidationError(Exception):
    """A checkpoint failed local validation and must not be pushed."""


REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
)

# Either chat_template.jinja exists OR tokenizer_config.json has a chat_template
# field. We require at least one.
TOKENIZER_FILES_ANY: tuple[str, ...] = (
    "chat_template.jinja",
    "tokenizer_config.json",
)


def _missing(path: Path, names: Iterable[str]) -> list[str]:
    return [n for n in names if not (path / n).is_file()]


def _has_chat_template(path: Path) -> bool:
    if (path / "chat_template.jinja").is_file():
        text = (path / "chat_template.jinja").read_text(encoding="utf-8")
        return bool(text.strip())
    cfg = path / "tokenizer_config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CheckpointValidationError(
                f"{cfg} is not valid JSON: {exc}"
            ) from exc
        tmpl = data.get("chat_template")
        if isinstance(tmpl, str) and tmpl.strip():
            return True
    return False


def validate_checkpoint(
    path: Path | str,
    *,
    expected_thinking: bool | None = None,
    vllm_check: bool = True,
    max_model_len: int = 4096,
) -> None:
    """Raise CheckpointValidationError on any failure."""
    p = Path(path)
    if not p.is_dir():
        raise CheckpointValidationError(f"checkpoint path is not a directory: {p}")

    if (p / "adapter_config.json").is_file() or (p / "adapter_model.safetensors").is_file():
        raise CheckpointValidationError(
            f"checkpoint at {p} looks like a PEFT/LoRA adapter. Merge it into "
            "the base model before pushing, e.g. `python -m flab.pipelines.merge_peft "
            "push.model_dir=<adapter_dir> output_dir=<merged_dir>`."
        )

    # 1. Required files.
    missing = _missing(p, REQUIRED_FILES)
    if missing:
        raise CheckpointValidationError(
            f"checkpoint at {p} is missing required files: {missing}"
        )

    # 2. Tokenizer chat template.
    if not _has_chat_template(p):
        raise CheckpointValidationError(
            f"checkpoint at {p} has no chat_template (neither "
            "chat_template.jinja nor tokenizer_config.json:chat_template)"
        )

    # 3. Weights present.
    weight_files = list(p.glob("*.safetensors")) + list(p.glob("pytorch_model*.bin"))
    if not weight_files:
        raise CheckpointValidationError(
            f"checkpoint at {p} has no weight files (*.safetensors or pytorch_model*.bin)"
        )

    # 4. Tokenizer round-trip render + thinking-mode check.
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise CheckpointValidationError(
            "transformers must be installed to validate the chat template"
        ) from exc

    try:
        tok = AutoTokenizer.from_pretrained(p)
    except Exception as exc:  # noqa: BLE001 - want a single failure surface
        raise CheckpointValidationError(
            f"AutoTokenizer.from_pretrained({p}) failed: {exc}"
        ) from exc

    try:
        rendered = render_smoke(tok)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointValidationError(
            f"render_smoke failed on {p}: {exc}"
        ) from exc

    if expected_thinking is not None:
        try:
            template = tok.chat_template
            verify_template_thinking_setting(
                template,
                expected_thinking=expected_thinking,
            )
            # Older Qwen templates expose thinking mode through literal
            # `<think>` tags in the rendered prompt, so keep the stronger
            # round-trip assertion whenever that surface exists. Some newer
            # templates still mention `<think>` internally for other branches
            # but render no tag for the generation path we validate here, so
            # the rendered prompt — not the template source — is the right
            # discriminator.
            if "<think>" in rendered:
                verify_thinking_mode(rendered, expected_thinking=expected_thinking)
        except AssertionError as exc:
            raise CheckpointValidationError(str(exc)) from exc

    # 5. vLLM round-trip load (expensive — gated by vllm_check).
    if vllm_check:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise CheckpointValidationError(
                "vllm must be installed to round-trip-check the checkpoint "
                "(pass vllm_check=False to skip)"
            ) from exc
        try:
            _llm = LLM(
                model=str(p),
                max_model_len=max_model_len,
                gpu_memory_utilization=0.4,
                enforce_eager=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise CheckpointValidationError(
                f"vLLM failed to load checkpoint at {p}: {exc}"
            ) from exc
        del _llm  # release before push


def push_to_hub(
    local_dir: Path | str,
    repo_id: str,
    *,
    private: bool = False,
    commit_message: str | None = None,
    token: str | None = None,
) -> str:
    """Upload `local_dir` to `repo_id` on the HF hub. Validate first."""
    from huggingface_hub import HfApi, create_repo

    p = Path(local_dir)
    create_repo(repo_id, repo_type="model", private=private, exist_ok=True, token=token)
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(p),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message or f"flab: push {p.name}",
    )
    return f"https://huggingface.co/{repo_id}"
