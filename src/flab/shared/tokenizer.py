"""Tokenizer persistence: save with the modified chat template baked in.

The CI loads tokenizers via `AutoTokenizer.from_pretrained(...)` and reads the
chat template from either `chat_template.jinja` or `tokenizer_config.json`. We
write both so neither code path drops it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .chat_template import apply_to_tokenizer, save_chat_template_jinja

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def save_tokenizer_with_template(
    tok: "PreTrainedTokenizerBase",
    out_dir: Path,
    *,
    thinking: bool,
    boxed_instruction: bool | str = False,
) -> None:
    """Apply the thinking-mode override, then save the tokenizer + a standalone
    chat_template.jinja into `out_dir`.

    Call this once per training run, right before pushing to HF.
    """
    out_dir = Path(out_dir)
    apply_to_tokenizer(tok, thinking=thinking, boxed_instruction=boxed_instruction)
    tok.save_pretrained(out_dir)
    save_chat_template_jinja(tok.chat_template, out_dir)

    # Some Transformers versions externalize chat templates to
    # `chat_template.jinja` and omit `chat_template` from tokenizer_config.json.
    # The course runtime we actually evaluate under loads the latter path, so
    # keep the two serialized sources explicitly in sync.
    config_path = out_dir / "tokenizer_config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["chat_template"] = tok.chat_template
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
