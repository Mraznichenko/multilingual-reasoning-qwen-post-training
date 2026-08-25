#!/usr/bin/env python3
"""Build shuffled-option eval rows from multilingual generations artifacts."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


LETTERS = "ABCDEFGHIJKLMNOPQRST"
BOXED_RE = re.compile(r"\\boxed\s*\{\s*([A-T])\s*\}", re.IGNORECASE)
OPTION_RE = re.compile(r"(?<![A-Za-z0-9])([A-T])\)\s*")
TRAILING_ANSWER_RE = re.compile(
    r"\s+(Answer|Risposta|Respuesta|Antwort|Ответ|答案|उत्तर)\s*:\s*$"
)


def _normalize_gold(value: str) -> str:
    boxed = BOXED_RE.search(value)
    if boxed:
        value = boxed.group(1)
    value = value.strip().upper()
    if len(value) != 1 or value not in LETTERS:
        raise ValueError(f"unsupported gold label: {value!r}")
    return value


def _parse_options(prompt: str) -> tuple[str, list[str], list[str], str] | None:
    matches = list(OPTION_RE.finditer(prompt))
    if len(matches) < 2:
        return None
    labels = [match.group(1).upper() for match in matches]
    if len(labels) > len(LETTERS):
        return None
    if labels != [LETTERS[idx] for idx in range(len(labels))]:
        return None

    stem = prompt[: matches[0].start()].rstrip()
    options: list[str] = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(prompt)
        options.append(prompt[match.end() : end].strip())
    if any(not option for option in options):
        return None

    suffix = ""
    suffix_match = TRAILING_ANSWER_RE.search(options[-1])
    if suffix_match:
        suffix = suffix_match.group(0).strip()
        options[-1] = options[-1][: suffix_match.start()].rstrip()
        if not options[-1]:
            return None
    return stem, labels, options, suffix


def _shuffle_prompt(
    prompt: str,
    gold: str,
    rng: random.Random,
) -> tuple[str, str] | None:
    parsed = _parse_options(prompt)
    if parsed is None:
        return None
    stem, labels, options, suffix = parsed
    old_gold = _normalize_gold(gold)
    if old_gold not in labels:
        return None

    order = list(range(len(options)))
    for _ in range(16):
        rng.shuffle(order)
        if order != list(range(len(options))):
            break
    if order == list(range(len(options))):
        return None

    old_gold_idx = labels.index(old_gold)
    new_gold = labels[order.index(old_gold_idx)]
    rendered_options = [
        f"{labels[new_idx]}) {options[old_idx]}"
        for new_idx, old_idx in enumerate(order)
    ]
    rendered = f"{stem} {' '.join(rendered_options)}"
    if suffix:
        rendered = f"{rendered} {suffix}"
    return rendered, new_gold


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_rows(
    input_path: Path,
    *,
    variants: int,
    seed: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for row_idx, row in enumerate(_read_jsonl(input_path)):
        prompt = row.get("prompt")
        answer = row.get("answer")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            stats["skipped_bad_schema"] += 1
            continue
        stats["input_rows"] += 1
        for variant_idx in range(variants):
            shuffled = _shuffle_prompt(prompt, answer, rng)
            if shuffled is None:
                stats["skipped_unshufflable"] += 1
                break
            shuffled_prompt, shuffled_gold = shuffled
            out.append(
                {
                    "prompt": shuffled_prompt,
                    "answer": shuffled_gold,
                    "source": "multilingual_shuffled_eval",
                    "original_index": row_idx,
                    "shuffle_variant": variant_idx,
                    "original_answer": _normalize_gold(answer),
                }
            )
            stats["rows_total"] += 1
    return out, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats-output", type=Path)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2601)
    args = parser.parse_args()

    if args.variants <= 0:
        raise SystemExit("--variants must be positive")
    rows, stats = build_rows(args.input, variants=args.variants, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats_path = args.stats_output or args.output.with_suffix(".stats.json")
    stats_path.write_text(
        json.dumps(dict(stats.most_common()), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} rows to {args.output}")
    print(stats_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
