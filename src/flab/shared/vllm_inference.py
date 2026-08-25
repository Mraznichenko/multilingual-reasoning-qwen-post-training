"""Local vLLM inference that mirrors the CI's path exactly.

The CI uses vLLM batch inference, applies the chat template through
`tokenizer.apply_chat_template(messages, add_generation_prompt=True)`, then
hands the string to vLLM with `n=8` completions per prompt and max_model_len
= 4096. We do the same here so local eval reproduces CI behavior.

We deliberately do NOT use vLLM's `LLM.chat(...)` helper — its argument
surface has drifted between versions, and the CI takes the lower-level path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM


@dataclass
class GenCfg:
    n: int = 8
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = -1
    max_tokens: int = 4096
    seed: int | None = None
    stop: tuple[str, ...] = field(default_factory=tuple)


def load_llm(model_dir: str | Path, *, max_model_len: int = 4096,
             dtype: str = "bfloat16", gpu_memory_utilization: float = 0.9) -> "LLM":
    """Instantiate a vLLM engine pointed at a local checkpoint dir or HF id."""
    from vllm import LLM

    return LLM(
        model=str(model_dir),
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=False,
    )


def vllm_generate(
    llm: "LLM",
    prompts: list[str],
    cfg: GenCfg,
) -> list[list[str]]:
    """Generate `cfg.n` completions per prompt.

    Returns a list of lists: one inner list of `cfg.n` strings per input prompt.
    Prompts must already be chat-template-rendered strings (we don't apply the
    template here — the caller does, the same way the CI does).
    """
    from vllm import SamplingParams

    sampling = SamplingParams(
        n=cfg.n,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        max_tokens=cfg.max_tokens,
        seed=cfg.seed,
        stop=list(cfg.stop) if cfg.stop else None,
    )
    outputs = llm.generate(prompts, sampling, use_tqdm=False)

    results: list[list[str]] = []
    # vLLM may reorder outputs; index back by request_id / prompt — `generate`
    # in 0.x preserves input order, but we sort defensively.
    by_index = {out.request_id: out for out in outputs}
    if len(by_index) == len(prompts) and all(
        str(i) in by_index for i in range(len(prompts))
    ):
        ordered = [by_index[str(i)] for i in range(len(prompts))]
    else:
        ordered = outputs

    for out in ordered:
        completions = [c.text for c in out.outputs]
        if len(completions) != cfg.n:
            raise RuntimeError(
                f"vLLM returned {len(completions)} completions, expected n={cfg.n}"
            )
        results.append(completions)

    return results
