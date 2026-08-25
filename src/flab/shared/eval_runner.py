"""End-to-end local eval: load checkpoint → vLLM inference → CI scoring.

Composes `vllm_inference` with the existing `evaluate.score` module. Never
reimplements answer extraction — always routes through `evaluate.benchmarks`
so local results match the nightly CI score for the same generations.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from evaluate.score import score_generations
from evaluate.benchmarks import VALID_METHODS

from .dataset import Row, load_jsonl, render_inference_prompt
from .paths import VALIDATION_SAMPLES_DIR
from .vllm_inference import GenCfg, load_llm, vllm_generate

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


BENCHMARK_TO_METHOD: dict[str, str] = {
    "math": "boxed",
    "general_knowledge": "boxed",
    "knowledge": "boxed",
    "safety": "boxed",
    "multilingual": "boxed",
}


def _samples_path(domain: str, samples_dir: Path) -> Path:
    candidates = [
        samples_dir / f"{domain}.jsonl",
        # Course README uses "general_knowledge" for the file but "knowledge" for
        # the benchmark method — accept both.
        samples_dir / "general_knowledge.jsonl" if domain == "knowledge" else None,
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    raise FileNotFoundError(
        f"No validation samples for domain={domain!r} under {samples_dir}"
    )


def run_local_eval(
    model_dir: str | Path,
    *,
    domain: str,
    tok: "PreTrainedTokenizerBase",
    samples_dir: Path = VALIDATION_SAMPLES_DIR,
    rows: list[Row] | None = None,
    gen_cfg: GenCfg | None = None,
    max_model_len: int = 4096,
    out_path: Path | None = None,
    system_prompt: str | None = None,
    method: str | None = None,
) -> dict:
    """Run vLLM inference on eval rows for `domain` and score it with the same
    logic the nightly CI uses.

    By default rows come from the validation snapshot. Callers may pass `rows`
    explicitly to evaluate a larger dataset loaded by a domain data loader.
    Returns the dict produced by `evaluate.score.score_generations`. If
    `out_path` is given, writes the detailed result there as JSON and writes
    raw generations next to it for debugging scorer/format failures.
    """
    if gen_cfg is None:
        gen_cfg = GenCfg()
    if domain not in BENCHMARK_TO_METHOD:
        raise ValueError(
            f"domain={domain!r} not in {sorted(BENCHMARK_TO_METHOD)}"
        )
    method = method or BENCHMARK_TO_METHOD[domain]
    if method not in VALID_METHODS:
        raise ValueError(f"method={method!r} must be one of {VALID_METHODS}")
    if rows is None:
        path = _samples_path(domain, samples_dir)
        rows = list(load_jsonl(path))

    prompts: list[str] = [
        render_inference_prompt(row, tok, system=system_prompt)
        for row in rows
    ]

    llm = load_llm(model_dir, max_model_len=max_model_len)
    completions = vllm_generate(llm, prompts, gen_cfg)

    items = [
        {"prompt": row.prompt, "answer": row.answer, "completions": comp}
        for row, comp in zip(rows, completions)
    ]
    result = score_generations(items, method=method)
    by_language: dict[str, list[dict]] = {}
    by_regional_feature: dict[str, list[dict]] = {}
    for row, item in zip(rows, items):
        language = row.meta.get("language")
        if isinstance(language, str) and language:
            by_language.setdefault(language, []).append(item)
        regional_feature = row.meta.get("regional_feature")
        if isinstance(regional_feature, str) and regional_feature:
            by_regional_feature.setdefault(regional_feature, []).append(item)
    if by_language:
        result["by_language"] = {
            language: score_generations(lang_items, method=method)["metrics"]
            for language, lang_items in sorted(by_language.items())
        }
    if by_regional_feature:
        result["by_regional_feature"] = {
            feature: {
                **score_generations(feature_items, method=method)["metrics"],
                "n_problems": len(feature_items),
            }
            for feature, feature_items in sorted(by_regional_feature.items())
        }
    result["gen_cfg"] = asdict(gen_cfg)
    result["max_model_len"] = max_model_len
    result["domain"] = domain
    result["model_dir"] = str(model_dir)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        generations_path = out_path.with_name("generations.jsonl")
        rendered_prompts_path = out_path.with_name("rendered_prompts.jsonl")
        with generations_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with rendered_prompts_path.open("w", encoding="utf-8") as f:
            for row, rendered_prompt in zip(rows, prompts):
                f.write(
                    json.dumps(
                        {
                            "prompt": row.prompt,
                            "answer": row.answer,
                            "rendered_prompt": rendered_prompt,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        result["generations_path"] = str(generations_path)
        result["rendered_prompts_path"] = str(rendered_prompts_path)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))

    return result
