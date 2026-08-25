"""General-knowledge dataset loaders.

The proposal targets MMLU + ARC + CommonsenseQA + TriviaQA. Each loader returns
a list[Row] with prompt=question (MC options folded in with letter labels) and
answer=correct letter for MC or correct string for free-form.

Variable option counts (2 to 20) - see README.md "MC option counts vary from
2 to 20" - the formatter must accept arbitrary lengths.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, TYPE_CHECKING

from flab.shared.dataset import Row, load_jsonl
from flab.shared.paths import REPO_ROOT

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


DEFAULT_SMOKE_PATH = REPO_ROOT / "data" / "general_knowledge_smoke.jsonl"
MMLU_HF_ID = "cais/mmlu"
MMLU_DEFAULT_CONFIG = "all"
MMLU_TRAIN_SPLIT = "auxiliary_train"
ARC_HF_ID = "ai2_arc"
ARC_CHALLENGE_CONFIG = "ARC-Challenge"
ARC_EASY_CONFIG = "ARC-Easy"
COMMONSENSE_QA_HF_ID = "commonsense_qa"
COMMONSENSE_QA_CONFIG = "default"
TRIVIA_QA_HF_ID = "mandarjoshi/trivia_qa"
TRIVIA_QA_CONFIG = "rc.nocontext"

OPTION_COUNT_CALIBRATION_FACTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "Which of these is a planet in the Solar System?",
        "Mars",
        (
            "Sirius", "Andromeda", "Europa", "Titan", "Ceres", "Vega",
            "Betelgeuse", "Halley's Comet", "Ganymede", "Polaris", "Io",
            "Callisto", "Phobos", "Deimos", "Proxima Centauri", "Oort Cloud",
            "Kuiper Belt", "Moon", "Alpha Centauri",
        ),
    ),
    (
        "Which element has the chemical symbol Fe?",
        "Iron",
        (
            "Fluorine", "Francium", "Fermium", "Flerovium", "Phosphorus",
            "Iodine", "Indium", "Iridium", "Oxygen", "Gold", "Silver",
            "Copper", "Tin", "Lead", "Neon", "Argon", "Helium", "Carbon",
            "Sulfur",
        ),
    ),
    (
        "Which country has Tokyo as its capital?",
        "Japan",
        (
            "Canada", "Brazil", "France", "Italy", "Kenya", "Norway",
            "Mexico", "Egypt", "Peru", "Greece", "Spain", "Thailand",
            "Chile", "Morocco", "Ireland", "Poland", "Turkey", "Vietnam",
            "Argentina",
        ),
    ),
    (
        "Who wrote the novel Pride and Prejudice?",
        "Jane Austen",
        (
            "Mary Shelley", "George Eliot", "Virginia Woolf", "Emily Bronte",
            "Charlotte Bronte", "Charles Dickens", "Mark Twain",
            "Leo Tolstoy", "Herman Melville", "Oscar Wilde", "Jules Verne",
            "Agatha Christie", "Toni Morrison", "Edith Wharton",
            "Daphne du Maurier", "Louisa May Alcott", "Daniel Defoe",
            "Thomas Hardy", "Willa Cather",
        ),
    ),
    (
        "Which SI base unit measures electric current?",
        "Ampere",
        (
            "Kelvin", "Mole", "Candela", "Meter", "Second", "Kilogram",
            "Newton", "Joule", "Watt", "Volt", "Ohm", "Pascal", "Coulomb",
            "Tesla", "Weber", "Hertz", "Lumen", "Gray", "Sievert",
        ),
    ),
)


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _boxed_target(gold: str) -> str:
    return f"Final answer: \\boxed{{{gold.strip()}}}"


def _validate_target_format(target_format: str, allowed: set[str]) -> None:
    if target_format not in allowed:
        allowed_text = ", ".join(sorted(allowed))
        raise ValueError(f"target_format must be one of: {allowed_text}")


def _format_target(gold: str, target_format: str) -> str:
    return _boxed_target(gold) if target_format == "boxed" else gold.strip()


def _letter_label(idx: int) -> str:
    if idx < 0 or idx >= 26:
        raise ValueError(f"choice index out of range for A-Z labels: {idx}")
    return chr(ord("A") + idx)


def _answer_to_label(answer: Any, n_choices: int) -> str | None:
    """Normalize HF answer fields into an A-Z multiple-choice label."""
    if isinstance(answer, int):
        return _letter_label(answer) if 0 <= answer < n_choices else None

    if isinstance(answer, str):
        cleaned = answer.strip()
        if len(cleaned) == 1 and cleaned.isalpha():
            label = cleaned.upper()
            return label if ord(label) - ord("A") < n_choices else None
        if cleaned.isdigit():
            idx = int(cleaned)
            return _letter_label(idx) if 0 <= idx < n_choices else None

    return None


def _format_mc_prompt(question: str, choices: list[str]) -> str:
    options = "\n".join(
        f"{_letter_label(i)}. {choice.strip()}" for i, choice in enumerate(choices)
    )
    return f"{question.strip()}\n\nChoices:\n{options}"


def _load_hf_dataset(
    hf_id: str,
    config_name: str | None,
    *,
    split: str,
    streaming: bool,
    seed: int,
):
    from datasets import load_dataset

    args = (hf_id,) if config_name is None else (hf_id, config_name)
    ds = load_dataset(*args, split=split, streaming=streaming)
    if streaming:
        return ds.shuffle(seed=seed, buffer_size=10_000)
    return ds.shuffle(seed=seed)


def _labeled_choices(choices_obj: Any) -> tuple[list[str], list[str]] | None:
    if not isinstance(choices_obj, dict):
        return None

    raw_texts = choices_obj.get("text")
    raw_labels = choices_obj.get("label")
    if not isinstance(raw_texts, list):
        return None

    texts = [text.strip() for text in raw_texts if isinstance(text, str)]
    if len(texts) != len(raw_texts) or len(texts) < 2:
        return None

    if isinstance(raw_labels, list) and len(raw_labels) == len(texts):
        labels = [str(label).strip() for label in raw_labels]
    else:
        labels = [_letter_label(i) for i in range(len(texts))]

    return texts, labels


def _gold_from_labeled_answer(answer_key: Any, labels: list[str]) -> str | None:
    if isinstance(answer_key, str):
        cleaned = answer_key.strip()
        label_to_idx = {label.upper(): idx for idx, label in enumerate(labels)}
        if cleaned.upper() in label_to_idx:
            return _letter_label(label_to_idx[cleaned.upper()])
    return _answer_to_label(answer_key, len(labels))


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
    n = len(tok.encode(prompt, add_special_tokens=False)) \
        + len(tok.encode(answer, add_special_tokens=False))
    return n <= max_total_tokens


def _append_mc_row(
    rows: list[Row],
    *,
    question: str,
    choices: list[str],
    gold: str,
    target_format: str,
    tok: "PreTrainedTokenizerBase | None",
    max_total_tokens: int,
    meta: dict[str, Any],
) -> bool:
    prompt = _format_mc_prompt(question, choices)
    target = _format_target(gold, target_format)
    if not _tokens_in_budget(prompt, target, tok, max_total_tokens):
        return False
    rows.append(Row(prompt=prompt, answer=target, meta=meta))
    return True


def build_option_count_calibration_rows(
    *,
    limit: int | None = None,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Small synthetic MC set covering option counts 2 through 20.

    The hidden knowledge benchmark can use more than the usual four choices.
    MMLU/ARC/CommonsenseQA mostly teach A-E, so these rows lightly calibrate
    the output format for long option lists without overwhelming real data.
    """
    _validate_target_format(target_format, {"boxed", "label"})

    rows: list[Row] = []
    for n_choices in range(2, 21):
        for gold_idx in range(n_choices):
            fact = OPTION_COUNT_CALIBRATION_FACTS[
                (n_choices + gold_idx) % len(OPTION_COUNT_CALIBRATION_FACTS)
            ]
            question, correct, distractors = fact
            choices = list(distractors[: n_choices - 1])
            choices.insert(gold_idx, correct)
            gold = _letter_label(gold_idx)
            _append_mc_row(
                rows,
                question=question,
                choices=choices,
                gold=gold,
                target_format=target_format,
                tok=tok,
                max_total_tokens=max_total_tokens,
                meta={
                    "source": "option_count_calibration",
                    "target_format": target_format,
                    "n_choices": n_choices,
                    "gold": gold,
                },
            )

    random.Random(seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def _trivia_aliases(answer_obj: Any) -> list[str]:
    if not isinstance(answer_obj, dict):
        return []

    candidates: list[str] = []
    for key in ("value", "normalized_value", "matched_wiki_entity_name"):
        value = answer_obj.get(key)
        if isinstance(value, str):
            candidates.append(value)
    for key in ("aliases", "normalized_aliases"):
        values = answer_obj.get(key)
        if isinstance(values, list):
            candidates.extend(value for value in values if isinstance(value, str))

    aliases: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        cleaned = candidate.strip()
        dedupe_key = cleaned.casefold()
        if cleaned and dedupe_key not in seen:
            aliases.append(cleaned)
            seen.add(dedupe_key)
    return aliases


def load_general_knowledge_smoke(
    *,
    path: str | Path = DEFAULT_SMOKE_PATH,
    limit: int | None = None,
    seed: int = 0,
) -> list[Row]:
    """Load a tiny local MC set for SFT pipeline smoke tests.

    The JSONL stores gold labels as plain letters, mirroring validation samples.
    The SFT target is boxed here so training reinforces the CI output contract.
    """
    rows = list(load_jsonl(_resolve_repo_path(path)))
    random.Random(seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]

    boxed_rows: list[Row] = []
    for row in rows:
        gold = row.answer.strip()
        boxed_rows.append(Row(
            prompt=row.prompt,
            answer=_boxed_target(gold),
            meta={**row.meta, "gold": gold},
        ))
    return boxed_rows


def load_mmlu(
    *,
    limit: int | None = None,
    split: str = MMLU_TRAIN_SPLIT,
    config_name: str = MMLU_DEFAULT_CONFIG,
    streaming: bool = False,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Load MMLU from Hugging Face for general-knowledge SFT.

    The default split is `auxiliary_train`, which is the MMLU training split.
    Use `split="validation"` or `split="test"` explicitly for held-out checks.
    `target_format="boxed"` is for SFT; use `"label"` for evaluation rows.
    """
    _validate_target_format(target_format, {"boxed", "label"})

    ds = _load_hf_dataset(
        MMLU_HF_ID,
        config_name,
        split=split,
        streaming=streaming,
        seed=seed,
    )

    rows: list[Row] = []
    for idx, ex in enumerate(ds):
        if not isinstance(ex, dict):
            continue

        question = ex.get("question")
        raw_choices = ex.get("choices")
        if not isinstance(question, str) or not isinstance(raw_choices, list):
            continue

        choices = [choice for choice in raw_choices if isinstance(choice, str)]
        if (
            not question.strip()
            or len(choices) < 2
            or len(choices) != len(raw_choices)
        ):
            continue

        gold = _answer_to_label(ex.get("answer"), len(choices))
        if gold is None:
            continue

        subject = ex.get("subject")
        appended = _append_mc_row(
            rows,
            question=question,
            choices=choices,
            gold=gold,
            target_format=target_format,
            tok=tok,
            max_total_tokens=max_total_tokens,
            meta={
                "source": "mmlu",
                "hf_id": MMLU_HF_ID,
                "config": config_name,
                "split": split,
                "streaming": streaming,
                "target_format": target_format,
                "subject": subject if isinstance(subject, str) else "",
                "n_choices": len(choices),
                "gold": gold,
                "example_index": idx,
            },
        )
        if not appended:
            continue
        if limit is not None and len(rows) >= limit:
            break

    return rows


def load_arc(
    *,
    limit: int | None = None,
    split: str = "train",
    config_name: str = ARC_CHALLENGE_CONFIG,
    streaming: bool = False,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Load ARC Challenge/Easy as multiple-choice general-knowledge rows."""
    _validate_target_format(target_format, {"boxed", "label"})

    ds = _load_hf_dataset(
        ARC_HF_ID,
        config_name,
        split=split,
        streaming=streaming,
        seed=seed,
    )

    rows: list[Row] = []
    for idx, ex in enumerate(ds):
        if not isinstance(ex, dict):
            continue

        question = ex.get("question")
        parsed = _labeled_choices(ex.get("choices"))
        if not isinstance(question, str) or parsed is None or not question.strip():
            continue

        choices, labels = parsed
        gold = _gold_from_labeled_answer(ex.get("answerKey"), labels)
        if gold is None:
            continue

        appended = _append_mc_row(
            rows,
            question=question,
            choices=choices,
            gold=gold,
            target_format=target_format,
            tok=tok,
            max_total_tokens=max_total_tokens,
            meta={
                "source": "arc",
                "hf_id": ARC_HF_ID,
                "config": config_name,
                "split": split,
                "streaming": streaming,
                "target_format": target_format,
                "id": ex.get("id") if isinstance(ex.get("id"), str) else "",
                "n_choices": len(choices),
                "original_labels": labels,
                "gold": gold,
                "example_index": idx,
            },
        )
        if not appended:
            continue
        if limit is not None and len(rows) >= limit:
            break

    return rows


def load_commonsense_qa(
    *,
    limit: int | None = None,
    split: str = "train",
    config_name: str = COMMONSENSE_QA_CONFIG,
    streaming: bool = False,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Load CommonsenseQA as multiple-choice general-knowledge rows."""
    _validate_target_format(target_format, {"boxed", "label"})

    ds = _load_hf_dataset(
        COMMONSENSE_QA_HF_ID,
        config_name,
        split=split,
        streaming=streaming,
        seed=seed,
    )

    rows: list[Row] = []
    for idx, ex in enumerate(ds):
        if not isinstance(ex, dict):
            continue

        question = ex.get("question")
        parsed = _labeled_choices(ex.get("choices"))
        if not isinstance(question, str) or parsed is None or not question.strip():
            continue

        choices, labels = parsed
        gold = _gold_from_labeled_answer(ex.get("answerKey"), labels)
        if gold is None:
            continue

        concept = ex.get("question_concept")
        appended = _append_mc_row(
            rows,
            question=question,
            choices=choices,
            gold=gold,
            target_format=target_format,
            tok=tok,
            max_total_tokens=max_total_tokens,
            meta={
                "source": "commonsense_qa",
                "hf_id": COMMONSENSE_QA_HF_ID,
                "config": config_name,
                "split": split,
                "streaming": streaming,
                "target_format": target_format,
                "id": ex.get("id") if isinstance(ex.get("id"), str) else "",
                "question_concept": concept if isinstance(concept, str) else "",
                "n_choices": len(choices),
                "gold": gold,
                "example_index": idx,
            },
        )
        if not appended:
            continue
        if limit is not None and len(rows) >= limit:
            break

    return rows


def load_trivia_qa(
    *,
    limit: int | None = None,
    split: str = "train",
    config_name: str = TRIVIA_QA_CONFIG,
    streaming: bool = False,
    target_format: str = "boxed",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Load closed-book TriviaQA free-form questions.

    For SFT, `target_format="boxed"` boxes the canonical answer. For eval,
    `target_format="answer"` stores the alias list as JSON so the knowledge
    scorer can accept alternate phrasings.
    """
    _validate_target_format(target_format, {"boxed", "answer"})

    ds = _load_hf_dataset(
        TRIVIA_QA_HF_ID,
        config_name,
        split=split,
        streaming=streaming,
        seed=seed,
    )

    rows: list[Row] = []
    for idx, ex in enumerate(ds):
        if not isinstance(ex, dict):
            continue

        question = ex.get("question")
        aliases = _trivia_aliases(ex.get("answer"))
        if not isinstance(question, str) or not question.strip() or not aliases:
            continue

        gold = aliases[0]
        target = (
            _boxed_target(gold)
            if target_format == "boxed"
            else json.dumps(aliases, ensure_ascii=False)
        )
        prompt = question.strip()
        if not _tokens_in_budget(prompt, target, tok, max_total_tokens):
            continue

        rows.append(Row(
            prompt=prompt,
            answer=target,
            meta={
                "source": "trivia_qa",
                "hf_id": TRIVIA_QA_HF_ID,
                "config": config_name,
                "split": split,
                "streaming": streaming,
                "target_format": target_format,
                "question_id": (
                    ex.get("question_id")
                    if isinstance(ex.get("question_id"), str)
                    else ""
                ),
                "question_source": (
                    ex.get("question_source")
                    if isinstance(ex.get("question_source"), str)
                    else ""
                ),
                "gold": gold,
                "aliases": aliases,
                "example_index": idx,
            },
        ))
        if limit is not None and len(rows) >= limit:
            break

    return rows


def build_general_knowledge_sft_mix(
    *,
    n_mmlu: int = 25_000,
    n_arc_challenge: int = 1_200,
    n_arc_easy: int = 2_500,
    n_commonsense_qa: int = 9_500,
    n_trivia_qa: int = 12_000,
    n_option_calibration: int = 0,
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Build a boxed SFT mix for the general-knowledge specialist."""
    pieces: list[Row] = []
    if n_mmlu:
        pieces.extend(load_mmlu(
            limit=n_mmlu,
            split=MMLU_TRAIN_SPLIT,
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed,
        ))
    if n_arc_challenge:
        pieces.extend(load_arc(
            limit=n_arc_challenge,
            split="train",
            config_name=ARC_CHALLENGE_CONFIG,
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 1,
        ))
    if n_arc_easy:
        pieces.extend(load_arc(
            limit=n_arc_easy,
            split="train",
            config_name=ARC_EASY_CONFIG,
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 2,
        ))
    if n_commonsense_qa:
        pieces.extend(load_commonsense_qa(
            limit=n_commonsense_qa,
            split="train",
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 3,
        ))
    if n_trivia_qa:
        pieces.extend(load_trivia_qa(
            limit=n_trivia_qa,
            split="train",
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 4,
        ))
    if n_option_calibration:
        pieces.extend(build_option_count_calibration_rows(
            limit=n_option_calibration,
            target_format="boxed",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 5,
        ))

    random.Random(seed).shuffle(pieces)
    return pieces


def build_general_knowledge_eval_mix(
    *,
    n_mmlu: int = 500,
    n_arc_challenge: int = 500,
    n_arc_easy: int = 500,
    n_commonsense_qa: int = 500,
    n_trivia_qa: int = 500,
    mmlu_split: str = "test",
    arc_split: str = "validation",
    commonsense_qa_split: str = "validation",
    trivia_qa_split: str = "validation",
    tok: "PreTrainedTokenizerBase | None" = None,
    max_total_tokens: int = 3800,
    seed: int = 0,
) -> list[Row]:
    """Build an unboxed-reference eval mix for `eval.rows_source=data`."""
    pieces: list[Row] = []
    if n_mmlu:
        pieces.extend(load_mmlu(
            limit=n_mmlu,
            split=mmlu_split,
            target_format="label",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed,
        ))
    if n_arc_challenge:
        pieces.extend(load_arc(
            limit=n_arc_challenge,
            split=arc_split,
            config_name=ARC_CHALLENGE_CONFIG,
            target_format="label",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 1,
        ))
    if n_arc_easy:
        pieces.extend(load_arc(
            limit=n_arc_easy,
            split=arc_split,
            config_name=ARC_EASY_CONFIG,
            target_format="label",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 2,
        ))
    if n_commonsense_qa:
        pieces.extend(load_commonsense_qa(
            limit=n_commonsense_qa,
            split=commonsense_qa_split,
            target_format="label",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 3,
        ))
    if n_trivia_qa:
        pieces.extend(load_trivia_qa(
            limit=n_trivia_qa,
            split=trivia_qa_split,
            target_format="answer",
            tok=tok,
            max_total_tokens=max_total_tokens,
            seed=seed + 4,
        ))

    random.Random(seed).shuffle(pieces)
    return pieces
