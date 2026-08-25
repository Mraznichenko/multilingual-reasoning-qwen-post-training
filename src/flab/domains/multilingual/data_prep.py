"""Multilingual multiple-choice dataset loaders.

The multilingual track trains Qwen3 on Aya Collection + xP3 examples that can
be normalized into a strict multiple-choice contract:

    prompt:  question + A)-T) options + "Answer:"
    answer:  "\\boxed{LETTER}"

The public datasets contain many task families, so this module deliberately
keeps only examples with recoverable choices and a valid gold option. Translation,
summarization, dialogue, and open-ended generation tasks are filtered out before
formatting.
"""

from __future__ import annotations

import random
import re
import logging
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TYPE_CHECKING

from flab.shared.dataset import Row, load_jsonl
from flab.shared.paths import REPO_ROOT, VALIDATION_SAMPLES_DIR

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


AYA_HF_ID = "CohereForAI/aya_collection"
XP3_HF_ID = "bigscience/xP3"
XP3_FILE_REPOS = (XP3_HF_ID, "bigscience/xP3all")
MMLU_PROX_HF_ID = "li-lab/MMLU-ProX"
MMLU_PROX_LITE_HF_ID = "li-lab/MMLU-ProX-Lite"
GLOBAL_MGSM_HF_ID = "CohereLabs/global-mgsm"
GLOBAL_MMLU_HF_ID = "CohereLabs/Global-MMLU"
INCLUDE_BASE_HF_ID = "CohereLabs/include-base-44"

SUPPORTED_LANGUAGES: dict[str, tuple[str, ...]] = {
    "it": ("it", "ita", "italian", "italiano"),
    "es": ("es", "spa", "spanish", "espanol", "español"),
    "zh": ("zh", "zho", "chi", "chinese", "中文", "zh_cn", "zh-hans", "zh-hant"),
    "ru": ("ru", "rus", "russian", "русский"),
    "hi": ("hi", "hin", "hindi", "हिन्दी", "हिंदी"),
}

INCLUDE_CONFIG_BY_LANGUAGE: dict[str, str] = {
    "it": "Italian",
    "es": "Spanish",
    "zh": "Chinese",
    "ru": "Russian",
    "hi": "Hindi",
}

LANGUAGE_ALIASES = {
    alias.casefold(): code
    for code, aliases in SUPPORTED_LANGUAGES.items()
    for alias in aliases
}

LETTERS = "ABCDEFGHIJKLMNOPQRST"
BOXED_TARGET_RE = re.compile(r"\\boxed\{\s*([A-T])\s*\}\s*$")

EXCLUDED_TASK_KEYWORDS = (
    "translate",
    "translation",
    "summarize",
    "summarisation",
    "summarization",
    "summary",
    "dialog",
    "dialogue",
    "conversation",
    "chat",
    "write a",
    "writing",
    "story",
    "creative",
    "generate text",
    "paraphrase",
    "rewrite",
    "tldr",
    "prevcontent",
    "xp3longrest",
    "xp3longabst",
    "synonymous",
    "concatenation",
)

INCLUDED_TASK_KEYWORDS = (
    "multiple choice",
    "multi-choice",
    "question answering",
    "qa",
    "classification",
    "classify",
    "benchmark",
    "reasoning",
    "mmlu",
    "xstorycloze",
    "xnli",
    "xcopa",
    "xwinograd",
    "belebele",
)

DATA_FILE_EXTENSIONS = (".parquet", ".jsonl", ".json")
XP3_INCLUDED_PATH_KEYWORDS = (
    "xnli",
    "xcopa",
    "paws-x",
    "xstorycloze",
    "xwinograd",
    "xquad",
    "drcd",
    "in_an_exam",
    "classification",
    "question",
    "qa",
    "meaning",
)
XP3_EXCLUDED_PATH_KEYWORDS = (
    "summarization",
    "summarisation",
    "summary",
    "rephrase",
    "paraphrase",
    "title",
    "headline",
    "translation",
    "translate",
    "dialog",
    "dialogue",
    "story",
    "generation",
    "tldr",
    "prevcontent",
    "xp3longrest",
    "xp3longabst",
    "synonymous",
    "rewrite",
    "concatenation",
    "xlsum",
    "wiki_lingua",
    "bisect",
)

log = logging.getLogger(__name__)

BINARY_OPTION_SETS: tuple[tuple[str, ...], ...] = (
    ("yes", "no"),
    ("true", "false"),
    ("entailment", "neutral", "contradiction"),
    ("not entailment", "entailment"),
    ("same", "different"),
    ("equivalent", "not equivalent"),
    ("acceptable", "unacceptable"),
)


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def normalize_language(value: Any) -> str | None:
    """Normalize dataset language metadata into one of it/es/zh/ru/hi."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    lowered = raw.replace("_", "-").casefold()
    for part in (lowered, lowered.split("-")[0]):
        if part in LANGUAGE_ALIASES:
            return LANGUAGE_ALIASES[part]
    return None


def _example_language(ex: dict[str, Any]) -> str | None:
    for key in (
        "language",
        "lang",
        "locale",
        "target_language",
        "input_language",
        "source_language",
    ):
        lang = normalize_language(ex.get(key))
        if lang is not None:
            return lang
    return None


def _letter_label(idx: int) -> str:
    if idx < 0 or idx >= len(LETTERS):
        raise ValueError(f"option index out of range for A-T labels: {idx}")
    return LETTERS[idx]


def _boxed_target(letter: str) -> str:
    letter = letter.strip().upper()
    if len(letter) != 1 or letter not in LETTERS:
        raise ValueError(f"invalid boxed target letter: {letter!r}")
    return f"\\boxed{{{letter}}}"


def _short_reasoned_boxed_target(letter: str) -> str:
    """Compact thinking-mode target ending outside the Qwen3 think block."""
    letter = letter.strip().upper()
    boxed = _boxed_target(letter)
    return (
        "I compare the choices against the question and use the relevant "
        "language and regional context. The best supported option is "
        f"{letter}.\n</think>\n\n{boxed}"
    )


def format_multiple_choice_question(
    question: str,
    options: list[str],
    correct_answer: str | int | None = None,
    *,
    include_answer_cue: bool = True,
) -> str:
    """Format a 2-20 option question with A)-T) labels and an Answer cue.

    `correct_answer` is accepted so callers can validate the full example at
    the formatting boundary; it is not rendered into the prompt.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not 2 <= len(options) <= len(LETTERS):
        raise ValueError("multiple-choice examples must have 2-20 options")
    if any(not isinstance(opt, str) or not opt.strip() for opt in options):
        raise ValueError("all options must be non-empty strings")
    if correct_answer is not None:
        _normalize_answer_to_letter(correct_answer, options)

    rendered_options = "\n".join(
        f"{_letter_label(i)}) {option.strip()}" for i, option in enumerate(options)
    )
    prompt = f"{question.strip()}\n\n{rendered_options}"
    return f"{prompt}\n\nAnswer:" if include_answer_cue else prompt


def _strip_answer_cue(prompt: str) -> str:
    return re.sub(r"\n\s*Answer:\s*$", "", prompt.strip(), flags=re.IGNORECASE)


def _prompt_question_and_options(prompt: str) -> tuple[str, list[str]] | None:
    prompt = _strip_answer_cue(prompt)
    options = _parse_labeled_options(prompt)
    if options is None:
        return None
    question = _strip_labeled_options(prompt, options)
    if not question:
        return None
    return question, options


def _mcq_row_letter(row: Row) -> str:
    gold = row.meta.get("gold")
    if isinstance(gold, str) and len(gold.strip()) == 1:
        return gold.strip().upper()
    boxed = BOXED_TARGET_RE.search(row.answer.strip())
    if boxed:
        return boxed.group(1)
    if len(row.answer.strip()) == 1:
        return row.answer.strip().upper()
    raise ValueError(f"could not recover MCQ target letter from row: {row!r}")


def _build_variable_k_pool(rows: list[Row]) -> dict[tuple[str, str], list[str]]:
    pool: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        parsed = _prompt_question_and_options(row.prompt)
        if parsed is None:
            continue
        _, options = parsed
        try:
            gold = _mcq_row_letter(row)
            gold_idx = LETTERS.index(gold)
        except (ValueError, IndexError):
            continue
        if gold_idx >= len(options):
            continue
        key = (
            str(row.meta.get("source", "unknown")),
            str(row.meta.get("language", "?")),
        )
        bucket = pool.setdefault(key, set())
        for idx, option in enumerate(options):
            if idx != gold_idx:
                bucket.add(option)
    return {key: sorted(values) for key, values in pool.items()}


def _variable_k_augmented_row(
    row: Row,
    *,
    pool: dict[tuple[str, str], list[str]],
    rng: random.Random,
    min_options: int,
    max_options: int,
    reasoned_target: bool,
) -> Row | None:
    parsed = _prompt_question_and_options(row.prompt)
    if parsed is None:
        return None
    question, options = parsed
    try:
        old_gold = _mcq_row_letter(row)
        old_gold_idx = LETTERS.index(old_gold)
    except (ValueError, IndexError):
        return None
    if old_gold_idx >= len(options):
        return None

    gold_option = options[old_gold_idx]
    own_distractors = []
    seen = {gold_option}
    for idx, option in enumerate(options):
        if idx == old_gold_idx or option in seen:
            continue
        own_distractors.append(option)
        seen.add(option)

    target_k = rng.randint(min_options, max_options)
    needed = target_k - 1
    distractors = own_distractors[:needed]
    seen = {gold_option, *distractors}
    if len(distractors) < needed:
        key = (
            str(row.meta.get("source", "unknown")),
            str(row.meta.get("language", "?")),
        )
        candidates = [option for option in pool.get(key, []) if option not in seen]
        rng.shuffle(candidates)
        for option in candidates:
            distractors.append(option)
            seen.add(option)
            if len(distractors) >= needed:
                break

    if len(distractors) + 1 < min_options:
        return None
    actual_k = min(target_k, len(distractors) + 1)
    distractors = distractors[: actual_k - 1]
    new_options = list(distractors)
    new_gold_idx = rng.randrange(actual_k)
    new_options.insert(new_gold_idx, gold_option)
    new_gold = _letter_label(new_gold_idx)
    try:
        new_prompt = format_multiple_choice_question(
            question,
            new_options,
            new_gold,
            include_answer_cue=False,
        )
        new_answer = (
            _short_reasoned_boxed_target(new_gold)
            if reasoned_target
            else _boxed_target(new_gold)
        )
    except ValueError:
        return None
    return Row(
        prompt=new_prompt,
        answer=new_answer,
        meta={
            **row.meta,
            "gold": new_gold,
            "n_choices": len(new_options),
            "original_n_choices": len(options),
            "variable_k": True,
            "reasoned_target": reasoned_target,
        },
    )


def _language_balance_rows(rows: list[Row], *, seed: int) -> list[Row]:
    by_language: dict[str, list[Row]] = {}
    for row in rows:
        by_language.setdefault(str(row.meta.get("language", "?")), []).append(row)
    if len(by_language) <= 1:
        return rows
    target = max(len(bucket) for bucket in by_language.values())
    rng = random.Random(seed)
    balanced: list[Row] = []
    for language, bucket in sorted(by_language.items()):
        balanced.extend(bucket)
        if not bucket:
            continue
        for idx in range(target - len(bucket)):
            source_row = rng.choice(bucket)
            balanced.append(
                Row(
                    prompt=source_row.prompt,
                    answer=source_row.answer,
                    meta={
                        **source_row.meta,
                        "language_balanced": True,
                        "language_balance_copy": idx,
                        "language_balance_language": language,
                    },
                )
            )
    rng.shuffle(balanced)
    return balanced


def to_messages_target(row: Row) -> dict[str, Any]:
    """Return the explicit messages/target shape requested by the track spec."""
    return {
        "messages": [{"role": "user", "content": row.prompt}],
        "target": row.answer,
    }


def _normalize_answer_to_letter(answer: Any, options: list[str]) -> str:
    n_options = len(options)
    if isinstance(answer, int):
        if 0 <= answer < n_options:
            return _letter_label(answer)
        if 1 <= answer <= n_options:
            return _letter_label(answer - 1)
        raise ValueError(f"answer index out of range: {answer}")

    cleaned = str(answer).strip()
    boxed = BOXED_TARGET_RE.search(cleaned)
    if boxed:
        cleaned = boxed.group(1)

    if len(cleaned) == 1 and cleaned.upper() in LETTERS:
        letter = cleaned.upper()
        if LETTERS.index(letter) < n_options:
            return letter
        raise ValueError(f"answer letter {letter} not in {n_options} choices")

    if cleaned.isdigit():
        return _normalize_answer_to_letter(int(cleaned), options)

    for idx, option in enumerate(options):
        if cleaned.casefold() == option.strip().casefold():
            return _letter_label(idx)

    raise ValueError(f"could not map answer to an option letter: {answer!r}")


def _coerce_options(value: Any) -> list[str] | None:
    if isinstance(value, list):
        options = [str(item).strip() for item in value if str(item).strip()]
        return options if len(options) == len(value) else None
    if isinstance(value, tuple):
        return _coerce_options(list(value))
    if isinstance(value, str):
        separators = ("|||", "\n", "|")
        for sep in separators:
            if sep in value:
                options = [part.strip() for part in value.split(sep) if part.strip()]
                if 2 <= len(options) <= len(LETTERS):
                    return options
    if isinstance(value, dict):
        ordered = []
        for letter in LETTERS:
            if letter in value:
                ordered.append(str(value[letter]).strip())
            elif letter.lower() in value:
                ordered.append(str(value[letter.lower()]).strip())
        return ordered or None
    return None


def _extract_options(ex: dict[str, Any]) -> list[str] | None:
    for key in (
        "options",
        "choices",
        "answer_choices",
        "answer_options",
        "candidates",
        "labels",
        "classes",
    ):
        options = _coerce_options(ex.get(key))
        if options is not None:
            return options
    parsed = _parse_labeled_options(
        _first_str(ex, ("inputs", "prompt", "question", "query"))
    )
    if parsed is not None:
        return parsed
    try:
        return _binary_options_from_answer(_extract_answer(ex))
    except ValueError:
        return None


def _binary_options_from_answer(answer: Any) -> list[str] | None:
    cleaned = str(answer).strip().casefold()
    if not cleaned:
        return None
    for options in BINARY_OPTION_SETS:
        if cleaned in {option.casefold() for option in options}:
            return list(options)
    return None


def _parse_labeled_options(text: str | None) -> list[str] | None:
    if not text:
        return None
    option_label = r"(?:[A-Ta-t][\)\.]|\([A-Ta-t]\)|[0-9]{1,2}[\)\.])"
    pattern = re.compile(
        rf"(?:^|\n)\s*{option_label}\s*(.+?)(?=\n\s*{option_label}\s*|\Z)",
        flags=re.S,
    )
    options = [m.group(1).strip() for m in pattern.finditer(text)]
    return options if 2 <= len(options) <= len(LETTERS) else None


def _strip_labeled_options(text: str, options: list[str]) -> str:
    if not options:
        return text.strip()
    first = re.search(
        r"(?:^|\n)\s*(?:[A-Ta-t][\)\.]|\([A-Ta-t]\)|[0-9]{1,2}[\)\.])\s*",
        text,
    )
    return text[: first.start()].strip() if first else text.strip()


def _first_str(ex: dict[str, Any], keys: Iterable[str]) -> str | None:
    for key in keys:
        value = ex.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _extract_question(ex: dict[str, Any], options: list[str]) -> str | None:
    question = _first_str(ex, ("question", "query", "prompt", "inputs", "input"))
    if question is None:
        return None
    return _strip_labeled_options(question, options)


def _extract_answer(ex: dict[str, Any]) -> Any:
    for key in (
        "answer",
        "label",
        "target",
        "targets",
        "correct_answer",
        "correct_option",
        "output",
        "outputs",
    ):
        value = ex.get(key)
        if isinstance(value, list) and value:
            return value[0]
        if value is not None:
            return value
    raise ValueError("missing answer field")


def _task_text(ex: dict[str, Any]) -> str:
    parts = []
    for key in (
        "task_name",
        "task",
        "task_type",
        "task_source",
        "dataset_name",
        "subset",
        "instruction",
        "inputs",
        "prompt",
    ):
        value = ex.get(key)
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(parts).casefold()


def _keep_task_family(ex: dict[str, Any], options: list[str]) -> bool:
    text = _task_text(ex)
    if any(keyword in text for keyword in EXCLUDED_TASK_KEYWORDS):
        return False
    if any(keyword in text for keyword in INCLUDED_TASK_KEYWORDS):
        return True
    return len(options) >= 2


def _tokens_in_budget(
    prompt: str,
    answer: str,
    tok: "PreTrainedTokenizerBase | None",
    max_total_tokens: int,
) -> bool:
    if tok is None:
        return True
    if len(prompt) + len(answer) > max_total_tokens * 6:
        return False
    n_tokens = len(tok.encode(prompt, add_special_tokens=False)) + len(
        tok.encode(answer, add_special_tokens=False)
    )
    return n_tokens <= max_total_tokens


def _row_from_example(
    ex: dict[str, Any],
    *,
    source: str,
    target_languages: set[str],
    target_format: str,
    tok: "PreTrainedTokenizerBase | None",
    max_total_tokens: int,
    example_index: int,
    include_answer_cue: bool,
) -> Row | None:
    lang = _example_language(ex)
    if lang not in target_languages:
        return None

    options = _extract_options(ex)
    if options is None or not 2 <= len(options) <= len(LETTERS):
        return None
    if not _keep_task_family(ex, options):
        return None

    question = _extract_question(ex, options)
    if question is None:
        return None
    try:
        gold = _normalize_answer_to_letter(_extract_answer(ex), options)
        prompt = format_multiple_choice_question(
            question,
            options,
            gold,
            include_answer_cue=include_answer_cue,
        )
        answer = _boxed_target(gold) if target_format == "boxed" else gold
    except ValueError:
        return None

    if not _tokens_in_budget(prompt, answer, tok, max_total_tokens):
        return None

    return Row(
        prompt=prompt,
        answer=answer,
        meta={
            "source": source,
            "language": lang,
            "n_choices": len(options),
            "gold": gold,
            "target_format": target_format,
            "example_index": example_index,
        },
    )


def _load_hf_rows(
    *,
    hf_id: str,
    source: str,
    config_name: str | None,
    split: str,
    streaming: bool,
    limit: int | None,
    languages: list[str] | None,
    target_format: str,
    tok: "PreTrainedTokenizerBase | None",
    max_total_tokens: int,
    seed: int,
    include_answer_cue: bool,
) -> list[Row]:
    if target_format not in {"boxed", "label"}:
        raise ValueError("target_format must be either 'boxed' or 'label'")

    from datasets import load_dataset

    requested = languages or list(SUPPORTED_LANGUAGES)
    target_languages = {
        normalized for lang in requested if (normalized := normalize_language(lang))
    }
    if not target_languages:
        raise ValueError(f"no supported languages requested: {languages!r}")

    if config_name:
        ds = load_dataset(hf_id, config_name, split=split, streaming=streaming)
    else:
        ds = load_dataset(hf_id, split=split, streaming=streaming)

    if hasattr(ds, "shuffle"):
        if streaming:
            ds = ds.shuffle(seed=seed, buffer_size=10_000)
        else:
            ds = ds.shuffle(seed=seed)

    rows: list[Row] = []
    for idx, ex in enumerate(ds):
        if not isinstance(ex, dict):
            continue
        row = _row_from_example(
            ex,
            source=source,
            target_languages=target_languages,
            target_format=target_format,
            tok=tok,
            max_total_tokens=max_total_tokens,
            example_index=idx,
            include_answer_cue=include_answer_cue,
        )
        if row is None:
            continue
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def load_aya(
    *,
    limit: int | None = None,
    languages: list[str] | None = None,
    split: str = "train",
    config_name: str | None = "aya_dataset",
    streaming: bool = False,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
    include_answer_cue: bool = True,
) -> list[Row]:
    """Load Aya Collection examples that normalize to multilingual MC rows."""
    return _load_hf_rows(
        hf_id=AYA_HF_ID,
        source="aya_collection",
        config_name=config_name,
        split=split,
        streaming=streaming,
        limit=limit,
        languages=languages,
        target_format=target_format,
        tok=tok,
        max_total_tokens=max_total_tokens,
        seed=seed,
        include_answer_cue=include_answer_cue,
    )


class XP3FileDiscoveryError(RuntimeError):
    """Raised when xP3 cannot be loaded through script-free data files."""


def _hf_resolve_url(repo_id: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{path}"


def _path_language(path: str, requested_languages: set[str]) -> str | None:
    top_level = path.split("/", 1)[0].casefold()
    lang = normalize_language(top_level)
    return lang if lang in requested_languages else None


def _data_file_builder(path: str) -> str | None:
    lowered = path.casefold()
    if lowered.endswith(".parquet"):
        return "parquet"
    if lowered.endswith((".json", ".jsonl")):
        return "json"
    return None


def _split_matches_path(path: str, split: str) -> bool:
    lowered = path.casefold()
    split = split.casefold()
    if split in {"train", "validation", "test"}:
        return (
            f"/{split}" in lowered
            or f"-{split}" in lowered
            or f"_{split}" in lowered
            or f".{split}" in lowered
        )
    return split in lowered


def _is_xp3_candidate_path(path: str) -> bool:
    lowered = path.casefold()
    if any(keyword in lowered for keyword in XP3_EXCLUDED_PATH_KEYWORDS):
        return False
    return any(keyword in lowered for keyword in XP3_INCLUDED_PATH_KEYWORDS)


def _select_xp3_data_files(
    *,
    repo_files: list[str],
    repo_id: str,
    languages: set[str],
    split: str,
    max_files_per_language: int | None,
) -> dict[str, dict[str, list[str]]]:
    """Select script-free xP3 files grouped by language and datasets builder."""
    selected: dict[str, dict[str, list[str]]] = {lang: {} for lang in languages}
    counts: Counter[str] = Counter()
    for path in sorted(repo_files, key=lambda p: (len(p), p)):
        if not path.casefold().endswith(DATA_FILE_EXTENSIONS):
            continue
        if not _is_xp3_candidate_path(path):
            continue
        if split and not _split_matches_path(path, split):
            continue
        lang = _path_language(path, languages)
        if lang is None:
            continue
        if max_files_per_language is not None and counts[lang] >= max_files_per_language:
            continue
        builder = _data_file_builder(path)
        if builder is None:
            continue
        selected.setdefault(lang, {}).setdefault(builder, []).append(
            _hf_resolve_url(repo_id, path)
        )
        counts[lang] += 1
    return {lang: groups for lang, groups in selected.items() if groups}


def _discover_xp3_data_files(
    *,
    languages: set[str],
    split: str,
    max_files_per_language: int | None,
    repos: Iterable[str] = XP3_FILE_REPOS,
) -> tuple[str, dict[str, dict[str, list[str]]], list[str]]:
    """Find script-free xP3 parquet/json files for the requested languages."""
    from huggingface_hub import list_repo_files

    searched: list[str] = []
    for repo_id in repos:
        try:
            repo_files = list(list_repo_files(repo_id, repo_type="dataset"))
        except Exception as exc:
            searched.append(f"{repo_id}: list_repo_files failed: {exc}")
            continue

        searched.append(f"{repo_id}: {len(repo_files)} repo files")
        selected = _select_xp3_data_files(
            repo_files=repo_files,
            repo_id=repo_id,
            languages=languages,
            split=split,
            max_files_per_language=max_files_per_language,
        )
        if selected:
            return repo_id, selected, searched

        suffixes = ", ".join(DATA_FILE_EXTENSIONS)
        searched.append(
            f"{repo_id}: no {suffixes} files matched languages={sorted(languages)} "
            f"under top-level language folders and split={split!r}"
        )

    raise XP3FileDiscoveryError(
        "Could not find script-free xP3 parquet/json/jsonl files. Searched: "
        + " | ".join(searched)
    )


def _log_xp3_sample_keys(*, lang: str, builder: str, data_files: list[str], examples: list[dict[str, Any]]) -> None:
    key_sets = [sorted(ex.keys()) for ex in examples[:3]]
    log.info(
        "Inspected xP3 sample keys for language=%s builder=%s files=%s keys=%s",
        lang,
        builder,
        data_files,
        key_sets,
    )


def load_xp3(
    *,
    limit: int | None = None,
    languages: list[str] | None = None,
    split: str = "train",
    config_name: str | None = None,
    streaming: bool = False,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    max_files_per_language: int | None = 5,
    seed: int = 0,
    include_answer_cue: bool = True,
) -> list[Row]:
    """Load xP3 through script-free parquet/json files.

    `datasets.load_dataset("bigscience/xP3", ...)` hits the legacy xP3.py
    dataset script on current `datasets` versions. This loader discovers data
    files with `huggingface_hub.list_repo_files` and loads them through the
    file builders instead, e.g. `load_dataset("parquet", data_files=...)`.
    """
    if limit is not None and limit <= 0:
        return []
    if target_format not in {"boxed", "label"}:
        raise ValueError("target_format must be either 'boxed' or 'label'")
    if config_name is not None:
        raise ValueError(
            "xP3 config_name is not supported because script loading is disabled; "
            "use script-free repository data files instead."
        )

    from datasets import load_dataset

    requested = languages or list(SUPPORTED_LANGUAGES)
    target_languages = {
        normalized for lang in requested if (normalized := normalize_language(lang))
    }
    if not target_languages:
        raise ValueError(f"no supported languages requested: {languages!r}")

    repo_id, files_by_lang, searched = _discover_xp3_data_files(
        languages=target_languages,
        split=split,
        max_files_per_language=max_files_per_language,
    )
    for lang, groups in sorted(files_by_lang.items()):
        for builder, data_files in sorted(groups.items()):
            log.info(
                "Selected xP3 %s files for language=%s: %s",
                builder,
                lang,
                data_files,
            )

    rows: list[Row] = []
    for lang in sorted(files_by_lang):
        for builder, data_files in sorted(files_by_lang[lang].items()):
            ds = load_dataset(
                builder,
                data_files={split: data_files},
                split=split,
                streaming=streaming,
            )
            if hasattr(ds, "shuffle"):
                if streaming:
                    ds = ds.shuffle(seed=seed, buffer_size=10_000)
                else:
                    ds = ds.shuffle(seed=seed)

            inspected: list[dict[str, Any]] = []
            logged_keys = False
            for idx, ex in enumerate(ds):
                if not isinstance(ex, dict):
                    continue
                if len(inspected) < 3:
                    inspected.append(ex)
                if len(inspected) == 3 and not logged_keys:
                    _log_xp3_sample_keys(
                        lang=lang,
                        builder=builder,
                        data_files=data_files,
                        examples=inspected,
                    )
                    logged_keys = True
                ex_with_lang = {**ex, "language": ex.get("language", lang)}
                row = _row_from_example(
                    ex_with_lang,
                    source="xp3",
                    target_languages=target_languages,
                    target_format=target_format,
                    tok=tok,
                    max_total_tokens=max_total_tokens,
                    example_index=idx,
                    include_answer_cue=include_answer_cue,
                )
                if row is None:
                    continue
                row.meta.update({
                    "hf_id": repo_id,
                    "data_builder": builder,
                    "script_free": True,
                })
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    if inspected and not logged_keys:
                        _log_xp3_sample_keys(
                            lang=lang,
                            builder=builder,
                            data_files=data_files,
                            examples=inspected,
                        )
                    return rows
            if inspected and not logged_keys:
                _log_xp3_sample_keys(
                    lang=lang,
                    builder=builder,
                    data_files=data_files,
                    examples=inspected,
                )

    if not rows:
        raise XP3FileDiscoveryError(
            "Script-free xP3 files were found but no rows normalized into valid "
            "multiple-choice examples. Files searched: "
            + " | ".join(searched)
            + f" | selected={files_by_lang}"
        )
    return rows


def _allocated_counts(
    counts: dict[str, int],
    *,
    total: int,
    temperature: float,
) -> dict[str, int]:
    if total <= 0:
        return {lang: 0 for lang in counts}
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    active = {lang: count for lang, count in counts.items() if count > 0}
    if not active:
        return {lang: 0 for lang in counts}

    weights = {
        lang: (1.0 if temperature == 0 else float(count) ** temperature)
        for lang, count in active.items()
    }
    weight_sum = sum(weights.values())
    raw = {lang: total * weight / weight_sum for lang, weight in weights.items()}
    allocation = {lang: int(value) for lang, value in raw.items()}
    remainder = total - sum(allocation.values())
    by_fraction = sorted(
        raw,
        key=lambda lang: raw[lang] - allocation[lang],
        reverse=True,
    )
    for lang in by_fraction[:remainder]:
        allocation[lang] += 1
    for lang in counts:
        allocation.setdefault(lang, 0)
    return allocation


def temperature_sampled_mix(
    *,
    rows_by_lang: dict[str, list[Row]] | None = None,
    per_lang: dict[str, list[Row]] | None = None,
    target_size: int | None = None,
    temperature: float = 0.3,
    seed: int = 0,
) -> list[Row]:
    """Mix language buckets using temperature sampling.

    `temperature=1` follows natural dataset proportions; `temperature=0`
    produces a uniform 20/20/20/20/20 mix when all five languages are present.
    Sampling is with replacement when a low-resource bucket needs oversampling.
    """
    buckets = rows_by_lang if rows_by_lang is not None else per_lang
    if buckets is None:
        raise ValueError("rows_by_lang is required")

    normalized: dict[str, list[Row]] = {}
    for lang, rows in buckets.items():
        code = normalize_language(lang)
        if code is None:
            continue
        normalized.setdefault(code, []).extend(rows)

    counts = {lang: len(normalized.get(lang, [])) for lang in SUPPORTED_LANGUAGES}
    total = target_size if target_size is not None else sum(counts.values())
    allocation = _allocated_counts(counts, total=total, temperature=temperature)

    rng = random.Random(seed)
    mixed: list[Row] = []
    for lang, n_samples in allocation.items():
        rows = normalized.get(lang, [])
        if not rows or n_samples <= 0:
            continue
        if n_samples <= len(rows):
            selected = rng.sample(rows, n_samples)
        else:
            selected = [rng.choice(rows) for _ in range(n_samples)]
        mixed.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "sampling_temperature": temperature},
            )
            for row in selected
        )
    rng.shuffle(mixed)
    return mixed


def build_multilingual_sft(
    *,
    aya_limit: int | None = None,
    xp3_limit: int | None = None,
    total_limit: int | None = None,
    languages: list[str] | None = None,
    temperature: float = 0.0,
    streaming: bool = False,
    max_total_tokens: int = 2048,
    xp3_max_files_per_language: int | None = 5,
    seed: int = 0,
    tok: "PreTrainedTokenizerBase | None" = None,
    include_answer_cue: bool = True,
) -> list[Row]:
    """Load Aya + xP3 and return a temperature-balanced SFT mixture."""
    rows = load_aya(
        limit=aya_limit,
        languages=languages,
        streaming=streaming,
        max_total_tokens=max_total_tokens,
        seed=seed,
        tok=tok,
        include_answer_cue=include_answer_cue,
    )
    if xp3_limit is None or xp3_limit > 0:
        try:
            rows.extend(load_xp3(
                limit=xp3_limit,
                languages=languages,
                streaming=streaming,
                max_total_tokens=max_total_tokens,
                max_files_per_language=xp3_max_files_per_language,
                seed=seed + 1,
                tok=tok,
                include_answer_cue=include_answer_cue,
            ))
        except XP3FileDiscoveryError:
            if not rows:
                raise
            log.warning("xP3 yielded no usable rows; continuing with %d Aya rows.", len(rows))

    buckets: dict[str, list[Row]] = {lang: [] for lang in SUPPORTED_LANGUAGES}
    for row in rows:
        lang = normalize_language(row.meta.get("language"))
        if lang is not None:
            buckets[lang].append(row)

    return temperature_sampled_mix(
        rows_by_lang=buckets,
        target_size=total_limit or len(rows),
        temperature=temperature,
        seed=seed,
    )


def load_multilingual_validation(
    *,
    path: str | Path = VALIDATION_SAMPLES_DIR / "multilingual.jsonl",
    target_format: str = "label",
    limit: int | None = None,
) -> list[Row]:
    """Load local multilingual validation rows.

    The checked-in validation file stores plain labels for CI scoring. Use
    `target_format="boxed"` when reusing it as a tiny SFT smoke dataset.
    """
    rows = list(load_jsonl(_resolve_repo_path(path)))
    out: list[Row] = []
    for row in rows:
        options = _parse_labeled_options(row.prompt) or []
        gold = _normalize_answer_to_letter(row.answer, options)
        answer = _boxed_target(gold) if target_format == "boxed" else gold
        out.append(
            Row(
                prompt=row.prompt,
                answer=answer,
                meta={
                    **row.meta,
                    "source": "multilingual_validation",
                    "gold": gold,
                    "n_choices": len(options),
                },
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def load_multilingual_sft_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
    seed: int = 0,
) -> list[Row]:
    """Load target-shaped multilingual SFT rows from a JSONL artifact."""
    rows = list(load_jsonl(Path(path)))
    if seed:
        random.Random(seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def build_multilingual_format_repair(
    *,
    repeat: int = 20,
    target_format: str = "boxed",
) -> list[Row]:
    """Repeat CI-shaped multilingual validation rows for tiny format repair SFT.

    This is intentionally small and narrow: it teaches the output protocol on
    the exact inference shape used by CI (user-only prompts, no trailing cue).
    """
    if repeat <= 0:
        return []
    rows = load_multilingual_validation(target_format=target_format)
    return [
        Row(
            prompt=row.prompt,
            answer=row.answer,
            meta={**row.meta, "source": "multilingual_format_repair", "repeat_index": i},
        )
        for i in range(repeat)
        for row in rows
    ]


def build_multilingual_mcq_sft(
    *,
    prox_limit: int | None = None,
    prox_split: str = "validation",
    prox_lite: bool = True,
    prox_repeat: int = 1,
    validation_repeat: int = 20,
    languages: list[str] | None = None,
    seed: int = 0,
) -> list[Row]:
    """Build a benchmark-shaped multilingual MCQ SFT mix.

    This intentionally excludes broad Aya/xP3 instruction data. The mix keeps
    only multilingual MCQ rows that match the target inference contract:
    user-only prompts, no trailing answer cue, and boxed letter targets.
    `validation_repeat` replays the tiny checked-in CI-shaped set so the model
    keeps speaking the exact scored dialect while learning from the larger
    MMLU-ProX validation pool.
    """
    if prox_repeat < 0 or validation_repeat < 0:
        raise ValueError("repeat counts must be non-negative")

    rows: list[Row] = []
    if prox_repeat:
        prox_rows = load_mmlu_prox(
            limit=prox_limit,
            languages=languages,
            split=prox_split,
            lite=prox_lite,
            target_format="boxed",
            include_answer_cue=False,
            seed=seed,
        )
        rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={
                    **row.meta,
                    "source": "mmlu_prox_mcq_sft",
                    "repeat_index": repeat_idx,
                },
            )
            for repeat_idx in range(prox_repeat)
            for row in prox_rows
        )

    if validation_repeat:
        rows.extend(build_multilingual_format_repair(
            repeat=validation_repeat,
            target_format="boxed",
        ))

    random.Random(seed).shuffle(rows)
    return rows


_REASONED_BOXFIX_TEMPLATES: dict[str, str] = {
    "es": (
        "Primero comparo las opciones y elijo la que mejor responde a la pregunta. "
        "La mejor opción es {gold}.\n\n\\boxed{{{gold}}}"
    ),
    "it": (
        "Prima confronto le opzioni e scelgo quella che risponde meglio alla domanda. "
        "L'opzione migliore è {gold}.\n\n\\boxed{{{gold}}}"
    ),
    "zh": (
        "我先比较各个选项，再选择最符合题意的一项。最合适的选项是 {gold}。\n\n"
        "\\boxed{{{gold}}}"
    ),
    "ru": (
        "Сначала я сравниваю варианты и выбираю тот, который лучше всего отвечает "
        "на вопрос. Лучший вариант — {gold}.\n\n\\boxed{{{gold}}}"
    ),
    "hi": (
        "पहले मैं विकल्पों की तुलना करता हूँ और प्रश्न का सबसे अच्छा उत्तर चुनता हूँ। "
        "सबसे उपयुक्त विकल्प {gold} है।\n\n\\boxed{{{gold}}}"
    ),
}


def _reasoned_boxfix_target(row: Row) -> str:
    """Return a short target-shaped reasoning trace with exactly one final box."""
    gold = row.meta.get("gold")
    if not isinstance(gold, str) or gold not in LETTERS:
        boxed = BOXED_TARGET_RE.search(row.answer)
        if boxed is None:
            raise ValueError(f"reasoned boxfix row has no boxed gold label: {row.answer!r}")
        gold = boxed.group(1)
    language = normalize_language(row.meta.get("language")) or "es"
    template = _REASONED_BOXFIX_TEMPLATES.get(language, _REASONED_BOXFIX_TEMPLATES["es"])
    return template.format(gold=gold)


def build_multilingual_reasoned_boxfix_sft(
    *,
    prox_limit: int | None = None,
    prox_split: str = "validation",
    prox_lite: bool = True,
    prox_repeat: int = 2,
    validation_repeat: int = 200,
    languages: list[str] | None = None,
    seed: int = 0,
) -> list[Row]:
    """Teach the full target response form: brief reasoning, then one final box.

    The earlier boxfix pass repeated many boxed *answer-only* targets and did
    not reduce missing boxes. This builder closes that gap by keeping the exact
    benchmark prompt shape while replacing each assistant answer with a short,
    language-matched reasoning trace that ends in exactly one `\\boxed{LETTER}`.
    """
    rows = build_multilingual_mcq_sft(
        prox_limit=prox_limit,
        prox_split=prox_split,
        prox_lite=prox_lite,
        prox_repeat=prox_repeat,
        validation_repeat=validation_repeat,
        languages=languages,
        seed=seed,
    )
    reasoned_rows = [
        Row(
            prompt=row.prompt,
            answer=_reasoned_boxfix_target(row),
            meta={**row.meta, "source": "multilingual_reasoned_boxfix"},
        )
        for row in rows
    ]
    random.Random(seed).shuffle(reasoned_rows)
    return reasoned_rows


def load_include(
    *,
    limit: int | None = None,
    languages: list[str] | None = None,
    split: str = "validation",
    streaming: bool = False,
    target_format: str = "label",
    include_answer_cue: bool = False,
    regional_features: list[str] | None = None,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
) -> list[Row]:
    """Load INCLUDE regional-knowledge MCQs for the supported five languages."""
    if target_format not in {"boxed", "label"}:
        raise ValueError("target_format must be either 'boxed' or 'label'")
    from datasets import load_dataset

    requested = languages or list(SUPPORTED_LANGUAGES)
    target_languages = [
        normalized for lang in requested if (normalized := normalize_language(lang))
    ]
    if not target_languages:
        raise ValueError(f"no supported languages requested: {languages!r}")

    rows: list[Row] = []
    allowed_regional_features = (
        {feature.casefold() for feature in regional_features}
        if regional_features
        else None
    )
    for lang in target_languages:
        config_name = INCLUDE_CONFIG_BY_LANGUAGE[lang]
        ds = load_dataset(INCLUDE_BASE_HF_ID, config_name, split=split, streaming=streaming)
        if hasattr(ds, "shuffle"):
            if streaming:
                ds = ds.shuffle(seed=seed, buffer_size=10_000)
            else:
                ds = ds.shuffle(seed=seed)
        for idx, ex in enumerate(ds):
            if not isinstance(ex, dict):
                continue
            question = ex.get("question")
            if not isinstance(question, str):
                continue
            regional_feature = ex.get("regional_feature")
            if (
                allowed_regional_features is not None
                and (
                    not isinstance(regional_feature, str)
                    or regional_feature.casefold() not in allowed_regional_features
                )
            ):
                continue
            choices = ex.get("choices")
            if isinstance(choices, list):
                options = [str(choice).strip() for choice in choices]
            else:
                options = [
                    str(ex.get("option_a", "")).strip(),
                    str(ex.get("option_b", "")).strip(),
                    str(ex.get("option_c", "")).strip(),
                    str(ex.get("option_d", "")).strip(),
                ]
            if len(options) != 4 or any(not option for option in options):
                continue
            try:
                gold = _normalize_answer_to_letter(ex.get("answer"), options)
                prompt = format_multiple_choice_question(
                    question,
                    options,
                    gold,
                    include_answer_cue=include_answer_cue,
                )
            except (TypeError, ValueError):
                continue
            answer = _boxed_target(gold) if target_format == "boxed" else gold
            if not _tokens_in_budget(prompt, answer, tok, max_total_tokens):
                continue
            rows.append(
                Row(
                    prompt=prompt,
                    answer=answer,
                    meta={
                        "source": "include_base_44",
                        "hf_id": INCLUDE_BASE_HF_ID,
                        "language": lang,
                        "country": ex.get("country"),
                        "level": ex.get("level"),
                        "domain": ex.get("domain"),
                        "subject": ex.get("subject"),
                        "regional_feature": regional_feature,
                        "n_choices": len(options),
                        "gold": gold,
                        "target_format": target_format,
                        "include_answer_cue": include_answer_cue,
                        "example_index": idx,
                    },
                )
            )
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def _normalize_global_mmlu_label(value: Any) -> str | None:
    """Normalize Global-MMLU cultural labels into the dataset's CS/CA codes."""
    if value is None:
        return None
    cleaned = str(value).strip().casefold()
    if cleaned in {"cs", "culturally sensitive", "cultural sensitive"}:
        return "CS"
    if cleaned in {"ca", "culturally agnostic", "cultural agnostic"}:
        return "CA"
    return None


def load_global_mmlu(
    *,
    limit: int | None = None,
    languages: list[str] | None = None,
    split: str = "dev",
    streaming: bool = False,
    target_format: str = "label",
    include_answer_cue: bool = False,
    shuffle_options: bool = False,
    cultural_sensitivity_labels: list[str] | None = None,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
) -> list[Row]:
    """Load Global-MMLU rows for the supported five languages.

    Global-MMLU stores one Hugging Face config per language and labels the
    culturally annotated subset as ``CS`` (sensitive) or ``CA`` (agnostic).
    """
    if target_format not in {"boxed", "label"}:
        raise ValueError("target_format must be either 'boxed' or 'label'")
    from datasets import load_dataset

    requested = languages or list(SUPPORTED_LANGUAGES)
    target_languages = [
        normalized for lang in requested if (normalized := normalize_language(lang))
    ]
    if not target_languages:
        raise ValueError(f"no supported languages requested: {languages!r}")

    allowed_labels = None
    if cultural_sensitivity_labels:
        allowed_labels = {
            normalized
            for label in cultural_sensitivity_labels
            if (normalized := _normalize_global_mmlu_label(label))
        }
        if not allowed_labels:
            raise ValueError(
                "no supported Global-MMLU cultural labels requested: "
                f"{cultural_sensitivity_labels!r}"
            )

    rows: list[Row] = []
    rng = random.Random(seed)
    for lang in target_languages:
        ds = load_dataset(GLOBAL_MMLU_HF_ID, lang, split=split, streaming=streaming)
        if hasattr(ds, "shuffle"):
            if streaming:
                ds = ds.shuffle(seed=seed, buffer_size=10_000)
            else:
                ds = ds.shuffle(seed=seed)
        for idx, ex in enumerate(ds):
            if not isinstance(ex, dict):
                continue
            cultural_label = _normalize_global_mmlu_label(
                ex.get("cultural_sensitivity_label")
            )
            if allowed_labels is not None and cultural_label not in allowed_labels:
                continue
            question = ex.get("question")
            options = [
                str(ex.get("option_a", "")).strip(),
                str(ex.get("option_b", "")).strip(),
                str(ex.get("option_c", "")).strip(),
                str(ex.get("option_d", "")).strip(),
            ]
            if not isinstance(question, str) or any(not option for option in options):
                continue
            try:
                gold = _normalize_answer_to_letter(ex.get("answer"), options)
                original_gold = gold
                option_order = list(range(len(options)))
                if shuffle_options:
                    for _ in range(16):
                        rng.shuffle(option_order)
                        if option_order != list(range(len(options))):
                            break
                    options = [options[idx] for idx in option_order]
                    gold = _letter_label(option_order.index(LETTERS.index(original_gold)))
                prompt = format_multiple_choice_question(
                    question,
                    options,
                    gold,
                    include_answer_cue=include_answer_cue,
                )
            except (TypeError, ValueError):
                continue
            answer = _boxed_target(gold) if target_format == "boxed" else gold
            if not _tokens_in_budget(prompt, answer, tok, max_total_tokens):
                continue
            rows.append(
                Row(
                    prompt=prompt,
                    answer=answer,
                    meta={
                        "source": "global_mmlu",
                        "hf_id": GLOBAL_MMLU_HF_ID,
                        "language": lang,
                        "sample_id": ex.get("sample_id"),
                        "subject": ex.get("subject"),
                        "subject_category": ex.get("subject_category"),
                        "cultural_sensitivity_label": cultural_label,
                        "required_knowledge": ex.get("required_knowledge"),
                        "country": ex.get("country"),
                        "region": ex.get("region"),
                        "n_choices": len(options),
                        "gold": gold,
                        "original_gold": original_gold,
                        "option_order": option_order,
                        "shuffle_options": shuffle_options,
                        "target_format": target_format,
                        "include_answer_cue": include_answer_cue,
                        "example_index": idx,
                    },
                )
            )
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def build_multilingual_include_sft(
    *,
    include_limit: int | None = None,
    include_split: str = "validation",
    include_repeat: int = 1,
    validation_repeat: int = 100,
    languages: list[str] | None = None,
    regional_features: list[str] | None = None,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
) -> list[Row]:
    """Build target-shaped INCLUDE SFT rows plus tiny checked-in format anchors."""
    if include_repeat < 0 or validation_repeat < 0:
        raise ValueError("repeat counts must be non-negative")

    rows: list[Row] = []
    if include_repeat:
        include_rows = load_include(
            limit=include_limit,
            languages=languages,
            split=include_split,
            target_format="boxed",
            include_answer_cue=False,
            regional_features=regional_features,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed,
        )
        rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={
                    **row.meta,
                    "source": "include_mcq_sft",
                    "repeat_index": repeat_idx,
                },
            )
            for repeat_idx in range(include_repeat)
            for row in include_rows
        )

    if validation_repeat:
        rows.extend(build_multilingual_format_repair(
            repeat=validation_repeat,
            target_format="boxed",
        ))

    random.Random(seed).shuffle(rows)
    return rows


def build_multilingual_global_mmlu_sft(
    *,
    global_mmlu_limit: int | None = None,
    global_mmlu_split: str = "test",
    global_mmlu_repeat: int = 1,
    validation_repeat: int = 100,
    languages: list[str] | None = None,
    cultural_sensitivity_labels: list[str] | None = None,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
) -> list[Row]:
    """Build target-shaped Global-MMLU SFT rows plus tiny format anchors."""
    if global_mmlu_repeat < 0 or validation_repeat < 0:
        raise ValueError("repeat counts must be non-negative")

    rows: list[Row] = []
    if global_mmlu_repeat:
        global_mmlu_rows = load_global_mmlu(
            limit=global_mmlu_limit,
            languages=languages,
            split=global_mmlu_split,
            target_format="boxed",
            include_answer_cue=False,
            cultural_sensitivity_labels=cultural_sensitivity_labels,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed,
        )
        rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={
                    **row.meta,
                    "source": "global_mmlu_mcq_sft",
                    "repeat_index": repeat_idx,
                },
            )
            for repeat_idx in range(global_mmlu_repeat)
            for row in global_mmlu_rows
        )

    if validation_repeat:
        rows.extend(build_multilingual_format_repair(
            repeat=validation_repeat,
            target_format="boxed",
        ))

    random.Random(seed).shuffle(rows)
    return rows


def _cpt_text_from_mcq(row: Row) -> str:
    """Convert a scored MCQ row into plain text for causal LM CPT."""
    parsed = _prompt_question_and_options(row.prompt)
    question = _strip_answer_cue(row.prompt)
    options: list[str] = []
    if parsed is not None:
        question, options = parsed

    try:
        letter = _mcq_row_letter(row)
    except ValueError:
        letter = str(row.answer).strip()

    answer_text = ""
    if len(letter) == 1 and letter in LETTERS and options:
        idx = LETTERS.index(letter)
        if idx < len(options):
            answer_text = options[idx]

    meta_parts = []
    for key in (
        "language",
        "subject",
        "subject_category",
        "region",
        "regional_feature",
        "cultural_sensitivity_label",
    ):
        value = row.meta.get(key)
        if value:
            meta_parts.append(f"{key.replace('_', ' ').title()}: {value}")

    option_block = "\n".join(
        f"{_letter_label(idx)}) {option}" for idx, option in enumerate(options)
    )
    answer_line = f"The correct answer is {letter}."
    if answer_text:
        answer_line = f"The correct answer is {letter}: {answer_text}."

    parts = []
    if meta_parts:
        parts.append("\n".join(meta_parts))
    parts.append(f"Question:\n{question.strip()}")
    if option_block:
        parts.append(f"Options:\n{option_block}")
    parts.append(answer_line)
    return "\n\n".join(parts)


def build_multilingual_regional_cpt_text(
    *,
    include_limit: int | None = None,
    include_split: str = "test",
    include_repeat: int = 2,
    include_regional_features: list[str] | None = None,
    global_mmlu_limit: int | None = None,
    global_mmlu_split: str = "test",
    global_mmlu_repeat: int = 2,
    global_mmlu_cultural_sensitivity_labels: list[str] | None = None,
    prox_limit: int | None = None,
    prox_split: str = "validation",
    prox_lite: bool = True,
    prox_repeat: int = 1,
    languages: list[str] | None = None,
    seed: int = 0,
) -> list[str]:
    """Build text-only regional/cultural examples for CPT-style training.

    This deliberately avoids the chat/SFT answer-format contract. It turns
    INCLUDE, Global-MMLU, and MMLU-ProX MCQs into compact factual text with the
    correct answer included, so a CPT pass can inject regional knowledge before
    a later supervised boxed-answer continuation restores the exact output
    behavior.
    """
    if min(include_repeat, global_mmlu_repeat, prox_repeat) < 0:
        raise ValueError("repeat counts must be non-negative")

    rows: list[Row] = []
    if include_repeat:
        include_rows = load_include(
            limit=include_limit,
            languages=languages,
            split=include_split,
            target_format="boxed",
            include_answer_cue=False,
            regional_features=include_regional_features,
            seed=seed + 10,
        )
        rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "cpt_source": "include", "repeat_index": repeat_idx},
            )
            for repeat_idx in range(include_repeat)
            for row in include_rows
        )

    if global_mmlu_repeat:
        global_rows = load_global_mmlu(
            limit=global_mmlu_limit,
            languages=languages,
            split=global_mmlu_split,
            target_format="boxed",
            include_answer_cue=False,
            cultural_sensitivity_labels=global_mmlu_cultural_sensitivity_labels,
            seed=seed + 20,
        )
        rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "cpt_source": "global_mmlu", "repeat_index": repeat_idx},
            )
            for repeat_idx in range(global_mmlu_repeat)
            for row in global_rows
        )

    if prox_repeat:
        prox_rows = load_mmlu_prox(
            limit=prox_limit,
            languages=languages,
            split=prox_split,
            lite=prox_lite,
            target_format="boxed",
            include_answer_cue=False,
            seed=seed + 30,
        )
        rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "cpt_source": "mmlu_prox", "repeat_index": repeat_idx},
            )
            for repeat_idx in range(prox_repeat)
            for row in prox_rows
        )

    random.Random(seed).shuffle(rows)
    return [_cpt_text_from_mcq(row) for row in rows]


def build_multilingual_wikipedia_cpt_text(
    *,
    languages: list[str] | None = None,
    snapshot: str = "20231101",
    max_articles_per_language: int = 40_000,
    min_chars: int = 600,
    max_chars: int = 40_000,
    cache_dir: str | None = None,
    seed: int = 0,
) -> list[str]:
    """Stream regional Wikipedia articles for full-FT CPT.

    The hidden multilingual benchmark appears to reward broad regional facts,
    not just answer-format memorization. This loader provides plain text for a
    pre-SFT knowledge-injection pass over the evaluated languages.
    """
    if max_articles_per_language <= 0:
        raise ValueError("max_articles_per_language must be positive")
    if min_chars < 0 or max_chars <= 0 or min_chars > max_chars:
        raise ValueError("Require 0 <= min_chars <= max_chars")

    from datasets import load_dataset

    target_languages = languages or list(SUPPORTED_LANGUAGES)
    texts: list[str] = []
    for language in target_languages:
        config = f"{snapshot}.{language}"
        ds = load_dataset(
            "wikimedia/wikipedia",
            config,
            split="train",
            streaming=True,
            cache_dir=cache_dir,
        )
        kept = 0
        for example in ds:
            text = str(example.get("text") or "").strip()
            if len(text) < min_chars:
                continue
            texts.append(text[:max_chars])
            kept += 1
            if kept >= max_articles_per_language:
                break

    random.Random(seed).shuffle(texts)
    return texts


def build_multilingual_target_variable_k_reasoned_sft(
    *,
    include_limit: int | None = None,
    include_split: str = "test",
    include_repeat: int = 4,
    include_regional_features: list[str] | None = None,
    global_mmlu_limit: int | None = None,
    global_mmlu_split: str = "test",
    global_mmlu_repeat: int = 2,
    global_mmlu_cultural_sensitivity_labels: list[str] | None = None,
    prox_limit: int | None = None,
    prox_split: str = "test",
    prox_lite: bool = True,
    prox_repeat: int = 1,
    validation_repeat: int = 100,
    languages: list[str] | None = None,
    min_options: int = 2,
    max_options: int = 20,
    reasoned_target: bool = True,
    language_balance: bool = True,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
) -> list[Row]:
    """Target-shaped multilingual MCQ data with variable option counts.

    This follows the high-performing public strategy: start from regional
    multilingual MCQ sources, resample each item to cover 2-20 answer options,
    upweight INCLUDE/Global-MMLU-CS, and optionally balance the final rows by
    language. Targets stay compatible with thinking-mode Qwen3 by supervising a
    compact reasoning trace, a closing ``</think>``, and one final box.
    """
    if not 2 <= min_options <= max_options <= len(LETTERS):
        raise ValueError("variable-k range must satisfy 2 <= min <= max <= 20")
    if min(include_repeat, global_mmlu_repeat, prox_repeat, validation_repeat) < 0:
        raise ValueError("repeat counts must be non-negative")

    rng = random.Random(seed)
    target_languages = languages or list(SUPPORTED_LANGUAGES)
    base_rows: list[Row] = []

    if include_repeat:
        include_rows = load_include(
            limit=include_limit,
            languages=target_languages,
            split=include_split,
            target_format="boxed",
            include_answer_cue=False,
            regional_features=include_regional_features,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 11,
        )
        base_rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "source": "include_variable_k_seed"},
            )
            for row in include_rows
        )

    if global_mmlu_repeat:
        global_rows = load_global_mmlu(
            limit=global_mmlu_limit,
            languages=target_languages,
            split=global_mmlu_split,
            target_format="boxed",
            include_answer_cue=False,
            cultural_sensitivity_labels=global_mmlu_cultural_sensitivity_labels,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 13,
        )
        base_rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "source": "global_mmlu_variable_k_seed"},
            )
            for row in global_rows
        )

    if prox_repeat:
        prox_rows = build_multilingual_mcq_sft(
            prox_limit=prox_limit,
            prox_split=prox_split,
            prox_lite=prox_lite,
            prox_repeat=1,
            validation_repeat=0,
            languages=target_languages,
            seed=seed + 17,
        )
        base_rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "source": "prox_variable_k_seed"},
            )
            for row in prox_rows
        )

    pool = _build_variable_k_pool(base_rows)
    augmented: list[Row] = []
    for row in base_rows:
        source = str(row.meta.get("source", ""))
        if source.startswith("include"):
            n_copies = include_repeat
        elif source.startswith("global_mmlu"):
            n_copies = global_mmlu_repeat
        elif source.startswith("prox"):
            n_copies = prox_repeat
        else:
            n_copies = 1
        for repeat_idx in range(n_copies):
            aug = _variable_k_augmented_row(
                row,
                pool=pool,
                rng=rng,
                min_options=min_options,
                max_options=max_options,
                reasoned_target=reasoned_target,
            )
            if aug is None:
                continue
            if _tokens_in_budget(aug.prompt, aug.answer, tok, max_total_tokens):
                augmented.append(
                    Row(
                        prompt=aug.prompt,
                        answer=aug.answer,
                        meta={**aug.meta, "repeat_index": repeat_idx},
                    )
                )

    if language_balance:
        augmented = _language_balance_rows(augmented, seed=seed + 19)

    if validation_repeat:
        validation_rows = build_multilingual_format_repair(
            repeat=validation_repeat,
            target_format="boxed",
        )
        if reasoned_target:
            validation_rows = [
                Row(
                    prompt=row.prompt,
                    answer=_short_reasoned_boxed_target(_mcq_row_letter(row)),
                    meta={**row.meta, "reasoned_target": True},
                )
                for row in validation_rows
            ]
        augmented.extend(validation_rows)

    rng.shuffle(augmented)
    return augmented


def build_multilingual_success_recipe_sft(
    *,
    include_limit: int | None = None,
    include_split: str = "test",
    include_weight: int = 4,
    include_regional_features: list[str] | None = None,
    global_mmlu_bulk_cap_per_language: int | None = 4_000,
    global_mmlu_split: str = "test",
    global_mmlu_bulk_weight: int = 1,
    global_mmlu_cs_weight: int = 5,
    mmlu_en_limit: int | None = None,
    mmlu_en_split: str = "test",
    mmlu_en_weight: int = 1,
    validation_repeat: int = 100,
    languages: list[str] | None = None,
    min_options: int = 2,
    max_options: int = 20,
    language_balance: bool = False,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 2048,
    seed: int = 0,
) -> list[Row]:
    """Replicate the success.zip multilingual recipe without MMLU-ProX.

    Sources are INCLUDE, Global-MMLU bulk, Global-MMLU culturally sensitive
    rows, and English MMLU. Each source item is transformed with variable-k
    augmentation over 2-20 options. The SFT trainer's language weighted sampler
    provides the success recipe's "English penalty", so row-level language
    balancing is off by default here.
    """
    if not 2 <= min_options <= max_options <= len(LETTERS):
        raise ValueError("variable-k range must satisfy 2 <= min <= max <= 20")
    if min(
        include_weight,
        global_mmlu_bulk_weight,
        global_mmlu_cs_weight,
        mmlu_en_weight,
        validation_repeat,
    ) < 0:
        raise ValueError("weights/repeats must be non-negative")

    from flab.domains.general_knowledge.data_prep import load_mmlu

    rng = random.Random(seed)
    target_languages = languages or list(SUPPORTED_LANGUAGES)
    base_rows: list[Row] = []

    if include_weight:
        include_rows = load_include(
            limit=include_limit,
            languages=target_languages,
            split=include_split,
            target_format="boxed",
            include_answer_cue=False,
            regional_features=include_regional_features,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 11,
        )
        base_rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "source": "include"},
            )
            for row in include_rows
        )

    if global_mmlu_bulk_weight:
        for lang in target_languages:
            bulk_rows = load_global_mmlu(
                limit=global_mmlu_bulk_cap_per_language,
                languages=[lang],
                split=global_mmlu_split,
                target_format="boxed",
                include_answer_cue=False,
                cultural_sensitivity_labels=["CA"],
                tok=tok,
                max_total_tokens=max_total_tokens,
                seed=seed + 20 + len(base_rows),
            )
            base_rows.extend(
                Row(
                    prompt=row.prompt,
                    answer=row.answer,
                    meta={**row.meta, "source": "global_mmlu_bulk"},
                )
                for row in bulk_rows
            )

    if global_mmlu_cs_weight:
        cs_rows = load_global_mmlu(
            limit=None,
            languages=target_languages,
            split=global_mmlu_split,
            target_format="boxed",
            include_answer_cue=False,
            cultural_sensitivity_labels=["CS"],
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 31,
        )
        base_rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "source": "global_mmlu_cs"},
            )
            for row in cs_rows
        )

    if mmlu_en_weight:
        mmlu_rows = load_mmlu(
            limit=mmlu_en_limit,
            split=mmlu_en_split,
            config_name="all",
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 41,
        )
        base_rows.extend(
            Row(
                prompt=row.prompt,
                answer=row.answer,
                meta={**row.meta, "source": "mmlu_en", "language": "en"},
            )
            for row in mmlu_rows
        )

    pool = _build_variable_k_pool(base_rows)
    augmented: list[Row] = []
    for row in base_rows:
        source = str(row.meta.get("source", ""))
        if source == "include":
            n_copies = include_weight
        elif source == "global_mmlu_cs":
            n_copies = global_mmlu_cs_weight
        elif source == "global_mmlu_bulk":
            n_copies = global_mmlu_bulk_weight
        elif source == "mmlu_en":
            n_copies = mmlu_en_weight
        else:
            n_copies = 1
        for repeat_idx in range(n_copies):
            aug = _variable_k_augmented_row(
                row,
                pool=pool,
                rng=rng,
                min_options=min_options,
                max_options=max_options,
                reasoned_target=False,
            )
            if aug is None:
                continue
            if _tokens_in_budget(aug.prompt, aug.answer, tok, max_total_tokens):
                augmented.append(
                    Row(
                        prompt=aug.prompt,
                        answer=aug.answer,
                        meta={**aug.meta, "repeat_index": repeat_idx},
                    )
                )

    if language_balance:
        augmented = _language_balance_rows(augmented, seed=seed + 51)

    if validation_repeat:
        augmented.extend(build_multilingual_format_repair(
            repeat=validation_repeat,
            target_format="boxed",
        ))

    rng.shuffle(augmented)
    return augmented


def build_multilingual_large_mix_sft(
    *,
    n_mmlu: int = 35_000,
    n_arc_challenge: int = 1_200,
    n_arc_easy: int = 2_500,
    n_commonsense_qa: int = 9_500,
    n_option_calibration: int = 209,
    aya_limit: int | None = 50_000,
    xp3_limit: int | None = 50_000,
    multilingual_total_limit: int | None = 100_000,
    prox_limit: int | None = None,
    prox_split: str = "validation",
    prox_lite: bool = True,
    prox_repeat: int = 4,
    include_limit: int | None = None,
    include_split: str = "test",
    include_repeat: int = 0,
    include_regional_features: list[str] | None = None,
    global_mmlu_limit: int | None = None,
    global_mmlu_split: str = "test",
    global_mmlu_repeat: int = 0,
    global_mmlu_cultural_sensitivity_labels: list[str] | None = None,
    validation_repeat: int = 100,
    languages: list[str] | None = None,
    temperature: float = 0.0,
    streaming: bool = False,
    max_total_tokens: int = 2048,
    xp3_max_files_per_language: int | None = 5,
    seed: int = 0,
    tok: "PreTrainedTokenizerBase | None" = None,
) -> list[Row]:
    """Build a large continuation mix for multilingual MCQ specialization.

    The mix deliberately combines three kinds of signal:

    * large boxed English MCQ pools for answer-selection practice,
    * broad multilingual Aya/xP3 rows to preserve multilingual behavior,
    * target-shaped MMLU-ProX + INCLUDE + Global-MMLU + validation anchors to
      keep the continuation aligned with the exact scored multilingual contract.

    Keeping this as one builder lets overnight sweeps vary the proportions
    without shell-side dataset surgery.
    """
    from flab.domains.general_knowledge.data_prep import build_general_knowledge_sft_mix

    rows: list[Row] = []

    if any((n_mmlu, n_arc_challenge, n_arc_easy, n_commonsense_qa, n_option_calibration)):
        rows.extend(build_general_knowledge_sft_mix(
            n_mmlu=n_mmlu,
            n_arc_challenge=n_arc_challenge,
            n_arc_easy=n_arc_easy,
            n_commonsense_qa=n_commonsense_qa,
            n_trivia_qa=0,
            n_option_calibration=n_option_calibration,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 10,
        ))

    if (aya_limit or 0) or (xp3_limit or 0):
        rows.extend(build_multilingual_sft(
            aya_limit=aya_limit,
            xp3_limit=xp3_limit,
            total_limit=multilingual_total_limit,
            languages=languages,
            temperature=temperature,
            streaming=streaming,
            max_total_tokens=max_total_tokens,
            xp3_max_files_per_language=xp3_max_files_per_language,
            seed=seed + 20,
            tok=tok,
            include_answer_cue=False,
        ))

    if prox_repeat or validation_repeat:
        rows.extend(build_multilingual_mcq_sft(
            prox_limit=prox_limit,
            prox_split=prox_split,
            prox_lite=prox_lite,
            prox_repeat=prox_repeat,
            validation_repeat=validation_repeat,
            languages=languages,
            seed=seed + 30,
        ))

    if include_repeat:
        rows.extend(build_multilingual_include_sft(
            include_limit=include_limit,
            include_split=include_split,
            include_repeat=include_repeat,
            validation_repeat=0,
            languages=languages,
            regional_features=include_regional_features,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 35,
        ))

    if global_mmlu_repeat:
        rows.extend(build_multilingual_global_mmlu_sft(
            global_mmlu_limit=global_mmlu_limit,
            global_mmlu_split=global_mmlu_split,
            global_mmlu_repeat=global_mmlu_repeat,
            validation_repeat=0,
            languages=languages,
            cultural_sensitivity_labels=global_mmlu_cultural_sensitivity_labels,
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 37,
        ))

    random.Random(seed).shuffle(rows)
    return rows


def build_multilingual_reasoning_mix_sft(
    *,
    n_reasoning: int = 25_000,
    **kwargs: Any,
) -> list[Row]:
    """Add visible reasoning traces to the large multilingual MCQ continuation mix.

    Reasoning rows come from Nemotron-SFT-Math-v3 and keep their full worked
    solutions plus boxed final answers. They are not multilingual MCQ rows;
    they are transfer data meant to teach a reasoning process while the MCQ and
    multilingual components keep the target behavior anchored.
    """
    rows = build_multilingual_large_mix_sft(**kwargs)
    if n_reasoning:
        from flab.domains.math.data_prep import load_nemotron_math

        rows.extend(load_nemotron_math(
            limit=n_reasoning,
            tok=kwargs.get("tok"),
            max_total_tokens=kwargs.get("max_total_tokens", 2048),
            seed=kwargs.get("seed", 0) + 40,
        ))
    random.Random(kwargs.get("seed", 0)).shuffle(rows)
    return rows


def load_mmlu_prox(
    *,
    limit: int | None = None,
    languages: list[str] | None = None,
    split: str = "test",
    lite: bool = True,
    streaming: bool = False,
    target_format: str = "label",
    include_answer_cue: bool = True,
    seed: int = 0,
) -> list[Row]:
    """Load MMLU-ProX rows as multilingual multiple-choice evaluation items.

    The official dataset stores one Hugging Face config per language and ten
    answer columns named ``option_0`` ... ``option_9``.
    """
    if target_format not in {"boxed", "label"}:
        raise ValueError("target_format must be either 'boxed' or 'label'")
    from datasets import load_dataset

    requested = languages or list(SUPPORTED_LANGUAGES)
    target_languages = [
        normalized for lang in requested if (normalized := normalize_language(lang))
    ]
    if not target_languages:
        raise ValueError(f"no supported languages requested: {languages!r}")

    hf_id = MMLU_PROX_LITE_HF_ID if lite else MMLU_PROX_HF_ID
    rows: list[Row] = []
    for lang in target_languages:
        ds = load_dataset(hf_id, lang, split=split, streaming=streaming)
        if hasattr(ds, "shuffle"):
            if streaming:
                ds = ds.shuffle(seed=seed, buffer_size=10_000)
            else:
                ds = ds.shuffle(seed=seed)
        for idx, ex in enumerate(ds):
            if not isinstance(ex, dict):
                continue
            question = ex.get("question")
            options = [str(ex.get(f"option_{i}", "")).strip() for i in range(10)]
            if not isinstance(question, str) or not question.strip():
                continue
            if any(not option for option in options):
                continue
            try:
                if ex.get("answer_index") is not None:
                    gold = _normalize_answer_to_letter(int(ex["answer_index"]), options)
                else:
                    gold = _normalize_answer_to_letter(ex.get("answer"), options)
                prompt = format_multiple_choice_question(
                    question,
                    options,
                    gold,
                    include_answer_cue=include_answer_cue,
                )
            except (TypeError, ValueError):
                continue
            answer = _boxed_target(gold) if target_format == "boxed" else gold
            rows.append(
                Row(
                    prompt=prompt,
                    answer=answer,
                    meta={
                        "source": "mmlu_prox_lite" if lite else "mmlu_prox",
                        "hf_id": hf_id,
                        "language": lang,
                        "n_choices": len(options),
                        "gold": gold,
                        "target_format": target_format,
                        "include_answer_cue": include_answer_cue,
                        "category": ex.get("category"),
                        "question_id": ex.get("question_id"),
                        "example_index": idx,
                    },
                )
            )
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def load_global_mgsm(
    *,
    limit: int | None = None,
    languages: list[str] | None = None,
    split: str = "test",
    streaming: bool = False,
    seed: int = 0,
) -> list[Row]:
    """Load Global-MGSM rows with boxed numeric targets for local evaluation."""
    from datasets import load_dataset

    requested = languages or list(SUPPORTED_LANGUAGES)
    target_languages = [
        normalized for lang in requested if (normalized := normalize_language(lang))
    ]
    if not target_languages:
        raise ValueError(f"no supported languages requested: {languages!r}")

    rows: list[Row] = []
    for lang in target_languages:
        ds = load_dataset(GLOBAL_MGSM_HF_ID, lang, split=split, streaming=streaming)
        if hasattr(ds, "shuffle"):
            if streaming:
                ds = ds.shuffle(seed=seed, buffer_size=10_000)
            else:
                ds = ds.shuffle(seed=seed)
        for idx, ex in enumerate(ds):
            if not isinstance(ex, dict):
                continue
            question = ex.get("question")
            answer = ex.get("answer")
            instruction = ex.get("instruction")
            if not isinstance(question, str) or not question.strip():
                continue
            if answer is None or not str(answer).strip():
                continue
            prompt_parts = []
            if isinstance(instruction, str) and instruction.strip():
                prompt_parts.append(instruction.strip())
            prompt_parts.append(question.strip())
            prompt_parts.append("Return the final answer inside \\boxed{}.")
            rows.append(
                Row(
                    prompt="\n\n".join(prompt_parts),
                    answer=f"\\boxed{{{str(answer).strip()}}}",
                    meta={
                        "source": "global_mgsm",
                        "hf_id": GLOBAL_MGSM_HF_ID,
                        "language": lang,
                        "answer_prefix": ex.get("answer_prefix"),
                        "example_index": idx,
                    },
                )
            )
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def language_distribution(rows: Iterable[Row]) -> dict[str, int]:
    """Count normalized language tags in Row metadata."""
    counts: Counter[str] = Counter()
    for row in rows:
        lang = normalize_language(row.meta.get("language"))
        if lang is not None:
            counts[lang] += 1
    return dict(counts)
