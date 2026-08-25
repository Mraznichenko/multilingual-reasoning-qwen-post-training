"""Unified dataset interface.

Every domain produces a list of `Row` objects with `prompt` and `answer`. The
SFT pipeline turns them into chat-formatted strings using the tokenizer's chat
template; the eval pipeline feeds `prompt` to inference and compares model
output against `answer`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .chat_template import BOXED_SYSTEM_INSTRUCTION

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass
class Row:
    """A single training/eval example. Mirrors validation_samples/*.jsonl schema."""
    prompt: str
    answer: str
    meta: dict[str, Any] = field(default_factory=dict)


class RowSchemaError(ValueError):
    """Raised when a JSON object fails the Row schema check."""


def validate_row(obj: Any) -> Row:
    """Coerce a dict into a Row, or raise RowSchemaError with a clear reason."""
    if not isinstance(obj, dict):
        raise RowSchemaError(f"row must be a dict, got {type(obj).__name__}")

    prompt = obj.get("prompt")
    if not isinstance(prompt, str):
        raise RowSchemaError(f"'prompt' must be a str, got {type(prompt).__name__}")
    if not prompt.strip():
        raise RowSchemaError("'prompt' must be non-empty")

    # Accept "answer" or "reference" (the CI accepts both).
    answer = obj.get("answer", obj.get("reference"))
    if not isinstance(answer, str):
        raise RowSchemaError(
            f"'answer' (or 'reference') must be a str, got {type(answer).__name__}"
        )

    meta = {k: v for k, v in obj.items() if k not in {"prompt", "answer", "reference"}}
    return Row(prompt=prompt, answer=answer, meta=meta)


def load_jsonl(path: Path | str) -> Iterator[Row]:
    """Yield validated Rows from a JSONL file. Fails fast on malformed lines."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RowSchemaError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            try:
                yield validate_row(obj)
            except RowSchemaError as exc:
                raise RowSchemaError(f"{p}:{lineno}: {exc}") from exc


def to_chat_messages(
    row: Row,
    *,
    system: str | None = BOXED_SYSTEM_INSTRUCTION,
    include_assistant: bool = False,
) -> list[dict[str, str]]:
    """Convert a Row into a list of chat messages.

    `include_assistant=True` appends the gold answer as the assistant turn,
    which is what the SFT formatter wants. For inference, leave it False.
    """
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": row.prompt})
    if include_assistant:
        msgs.append({"role": "assistant", "content": row.answer})
    return msgs


def render_sft_text(
    rows: Iterable[Row],
    tok: "PreTrainedTokenizerBase",
    *,
    system: str | None = BOXED_SYSTEM_INSTRUCTION,
) -> list[str]:
    """Render rows with the exact inference prefix followed by the gold answer.

    Qwen3's generation prompt can insert mode-specific tokens such as the empty
    `<think></think>` block used when thinking is disabled. Rendering a complete
    assistant message is therefore not guaranteed to share the same prefix that
    eval sees. SFT text is built from the inference prompt so train and eval
    agree byte-for-byte up to the first answer token.
    """
    texts: list[str] = []
    for row in rows:
        prompt = render_inference_prompt(row, tok, system=system)
        eos = getattr(tok, "eos_token", None) or ""
        texts.append(f"{prompt}{row.answer}{eos}")
    return texts


def render_inference_prompt(
    row: Row,
    tok: "PreTrainedTokenizerBase",
    *,
    system: str | None = None,
) -> str:
    """Render the prompt portion only for CI-style vLLM inference.

    The CI sends only the user prompt through the chat template. Pass `system`
    explicitly for diagnostics, not for leaderboard-equivalent eval.
    """
    msgs = to_chat_messages(row, system=system, include_assistant=False)
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
    )
