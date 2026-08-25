"""Chat template management for Qwen3 with thinking-mode forced at build time.

The CI does NOT pass `enable_thinking` to `apply_chat_template` — it only passes
`messages` and `add_generation_prompt=True`. So whichever mode we want must be the
template's default. We achieve that by prepending `{%- set enable_thinking = X %}`
to the template, idempotently.

The `\\boxed{...}` output contract is enforced through SFT data (every assistant
target ends with `\\boxed{...}`), not through template injection. The CI sends no
system message, so a template-baked instruction would be redundant once the model
has been trained — we expose `BOXED_SYSTEM_INSTRUCTION` here as a constant the SFT
pipeline can prepend as a system message during training.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# Note: leading/trailing newlines deliberately included — the prefix must be a
# self-contained Jinja statement that doesn't merge with the next tag.
THINKING_PREFIX_ON: str = "{%- set enable_thinking = true %}\n"
THINKING_PREFIX_OFF: str = "{%- set enable_thinking = false %}\n"

# Used by the SFT data pipeline and, optionally, by MC checkpoints whose saved
# template should enforce the boxed output contract at inference time.
BOXED_SYSTEM_INSTRUCTION: str = (
    "You are a careful reasoner. Solve the problem step by step, then write the "
    "final answer wrapped in \\boxed{...}. The grader reads ONLY the contents of "
    "the LAST \\boxed{} in your response, so put your final answer there and "
    "nowhere else."
)
MC_BOXED_TEMPLATE_INSTRUCTION: str = (
    "Answer with only one option letter wrapped as \\boxed{LETTER}. Do not explain."
)
REASONING_MC_TEMPLATE_INSTRUCTION: str = (
    "Solve the problem carefully. You may reason before answering. "
    "End with exactly one final answer in the form \\boxed{LETTER}."
)

# Regex matches any existing `{%- set enable_thinking = true|false %}` (with or
# without leading whitespace, with or without the trailing `-`).
_EXISTING_SETTER = re.compile(
    r"^\s*\{%-?\s*set\s+enable_thinking\s*=\s*(?:true|false)\s*-?%\}\s*\n?",
    flags=re.IGNORECASE,
)
_EXISTING_BOXED_PREFIX = re.compile(
    r'^\s*\{%-?\s*set\s+flab_boxed_instruction\s*=\s*".*?"\s*-?%\}\s*\n?',
    flags=re.IGNORECASE,
)
_BOXED_USER_INJECTION = (
    "{%- if message['role'] == 'user' %}{{ flab_boxed_instruction }}\n\n{%- endif %}"
)
_BOXED_SYSTEM_PREAMBLE = (
    "{%- if flab_boxed_instruction %}"
    "{{ '<|im_start|>system\\n' + flab_boxed_instruction + '<|im_end|>\\n' }}"
    "{%- endif %}"
)


def build_chat_template(
    *,
    base_template: str,
    thinking: bool,
    boxed_instruction: bool | str = False,
) -> str:
    """Return a Jinja template with `enable_thinking` forced to `thinking`.

    Idempotent: calling on an already-modified template strips the old setter
    before prepending the new one.
    """
    cleaned = _EXISTING_SETTER.sub("", base_template, count=1)
    cleaned = _EXISTING_BOXED_PREFIX.sub("", cleaned, count=1)
    instruction = (
        MC_BOXED_TEMPLATE_INSTRUCTION
        if boxed_instruction is True
        else boxed_instruction
        if isinstance(boxed_instruction, str)
        else None
    )
    if instruction:
        user_marker = "<|im_start|>{{ message['role'] }}\n"
        if _BOXED_USER_INJECTION not in cleaned:
            replacement = user_marker + _BOXED_USER_INJECTION
            replaced = cleaned.replace(user_marker, replacement, 1)
            if replaced == cleaned and _BOXED_SYSTEM_PREAMBLE not in cleaned:
                # Newer Qwen templates no longer contain the old literal
                # `message['role']` marker. Fall back to a deterministic
                # synthetic system preamble rather than silently writing a
                # dead boxed-instruction variable.
                cleaned = _BOXED_SYSTEM_PREAMBLE + cleaned
            else:
                cleaned = replaced
    prefix = THINKING_PREFIX_ON if thinking else THINKING_PREFIX_OFF
    boxed_prefix = (
        "{%- set flab_boxed_instruction = "
        + json.dumps(instruction)
        + " %}\n"
        if instruction
        else ""
    )
    return prefix + boxed_prefix + cleaned


def apply_to_tokenizer(tok, *, thinking: bool, boxed_instruction: bool | str = False) -> None:
    """Modify `tok.chat_template` in place. Raises if the tokenizer has no template."""
    base = getattr(tok, "chat_template", None)
    if not base:
        raise ValueError(
            "Tokenizer has no chat_template — cannot configure thinking mode. "
            "Loaded the wrong tokenizer?"
        )
    tok.chat_template = build_chat_template(
        base_template=base,
        thinking=thinking,
        boxed_instruction=boxed_instruction,
    )


def render_smoke(tok, user_msg: str = "What is 2+2?") -> str:
    """Render a single-user-message prompt the exact way the CI will."""
    return tok.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def verify_thinking_mode(rendered: str, *, expected_thinking: bool) -> None:
    """Assert the rendered prompt matches the expected thinking mode.

    Thinking ON  → ends with an open `<think>` tag (no matching close after).
    Thinking OFF → contains an empty `<think>...</think>` block.
    """
    has_empty_block = bool(re.search(r"<think>\s*</think>", rendered))
    has_dangling_open = (
        "<think>" in rendered
        and not has_empty_block
        and "</think>" not in rendered[rendered.rfind("<think>") + len("<think>"):]
    )

    if expected_thinking:
        if not has_dangling_open:
            raise AssertionError(
                "expected thinking=True (open <think> tag with no closer), but "
                f"rendered output does not match:\n{rendered!r}"
            )
    else:
        if not has_empty_block:
            raise AssertionError(
                "expected thinking=False (empty <think></think> block), but "
                f"rendered output does not match:\n{rendered!r}"
            )


def verify_template_thinking_setting(template: str, *, expected_thinking: bool) -> None:
    """Assert the saved template explicitly sets the expected thinking mode.

    Some newer Qwen templates no longer render literal ``<think>`` tags even
    though they still carry our canonical ``enable_thinking`` setter. For those
    templates, the saved template is the authoritative surface to validate.
    """
    match = _EXISTING_SETTER.match(template)
    if match is None:
        raise AssertionError(
            "chat template does not start with an explicit enable_thinking setter"
        )

    actual_thinking = "true" in match.group(0).lower()
    if actual_thinking != expected_thinking:
        raise AssertionError(
            f"expected template enable_thinking={expected_thinking}, but found "
            f"enable_thinking={actual_thinking}"
        )


def save_chat_template_jinja(template: str, out_dir: Path) -> Path:
    """Write the chat template to <out_dir>/chat_template.jinja for HF persistence.

    The CI loads tokenizers with `AutoTokenizer.from_pretrained(...)`, which
    prefers `chat_template.jinja` over the `chat_template` field in
    `tokenizer_config.json` when both exist. We save both to be safe — this
    function writes the standalone .jinja; the tokenizer.save_pretrained() call
    writes the config field.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "chat_template.jinja"
    path.write_text(template, encoding="utf-8")
    return path
