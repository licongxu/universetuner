"""MMLU-Pro 5-shot chain-of-thought prompts.

The wording matches TIGER-Lab's evaluator: a subject line, then validation
examples of the same category, then the question ending at
"Answer: Let's think step by step."
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

DEFAULT_MMLU_PRO_DIR = Path.home() / "llm_dataset" / "mmlu_pro"
LETTERS = "ABCDEFGHIJ"
INITIAL = (
    "The following are multiple choice questions (with answers) about {category}. "
    'Think step by step and then finish your answer with "the answer is (X)" '
    "where X is the correct letter choice.\n"
)
_ANSWER = re.compile(r"answer is \(?([A-J])\)?", re.IGNORECASE)


@dataclass(frozen=True)
class MMLUProExample:
    """One test item. The prompt is sent to the model and is not a result field."""

    question_id: int
    category: str
    prompt: str
    gold: str


def extract_mmlu_pro_letter(text: str | None) -> str | None:
    """Return the last `answer is (X)` letter in a completion."""
    matches = _ANSWER.findall(text or "")
    if not matches:
        return None
    return matches[-1].upper()


def visible_options(options: list[str]) -> list[str]:
    """Drop trailing N/A pads. Earlier choices keep their letter."""
    trimmed = list(options)
    while trimmed and trimmed[-1] == "N/A":
        trimmed.pop()
    if not trimmed:
        raise ValueError("question has no options")
    if len(trimmed) > len(LETTERS):
        raise ValueError(f"question has {len(trimmed)} options")
    return trimmed


def _as_dict(row: dict | pd.Series) -> dict:
    if isinstance(row, pd.Series):
        return row.to_dict()
    return row


def format_example(row: dict | pd.Series, *, include_answer: bool) -> str:
    example = _as_dict(row)
    options = visible_options(list(example["options"]))
    lines = ["Question:", str(example["question"]), "Options:"]
    for index, option in enumerate(options):
        lines.append(f"{LETTERS[index]}. {option}")
    if include_answer:
        cot = str(example["cot_content"]).replace(
            "A: Let's think step by step.",
            "Answer: Let's think step by step.",
        )
        lines.append(cot)
        lines.append("")
    else:
        lines.append("Answer: Let's think step by step.")
    return "\n".join(lines)


def shots_for(category: str, validation: list[dict], k: int) -> list[dict]:
    """First k validation rows of this category, in dataset order."""
    if k < 0:
        raise ValueError("k must be at least 0")
    chosen = [row for row in validation if row["category"] == category]
    if len(chosen) < k:
        raise ValueError(f"{category} has {len(chosen)} validation rows, need {k}")
    return chosen[:k]


def build_prompt(row: dict | pd.Series, validation: list[dict], k: int = 5) -> MMLUProExample:
    example = _as_dict(row)
    gold = str(example["answer"]).strip().upper()
    options = visible_options(list(example["options"]))
    if gold not in LETTERS[: len(options)]:
        raise ValueError(f"gold {gold} is outside the {len(options)} options")
    if int(example["answer_index"]) != LETTERS.index(gold):
        raise ValueError(
            f"answer {gold} does not match answer_index {example['answer_index']}"
        )
    parts = [INITIAL.format(category=example["category"])]
    for shot in shots_for(str(example["category"]), validation, k):
        parts.append(format_example(shot, include_answer=True))
    parts.append(format_example(example, include_answer=False))
    return MMLUProExample(
        question_id=int(example["question_id"]),
        category=str(example["category"]),
        prompt="\n".join(parts),
        gold=gold,
    )


def load_mmlu_pro(directory: Path | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Load the local test and validation parquet files."""
    root = Path(directory) if directory is not None else DEFAULT_MMLU_PRO_DIR
    test_path = root / "test.parquet"
    val_path = root / "validation.parquet"
    if not test_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f"MMLU-Pro parquet not found under {root}")
    test = pd.read_parquet(test_path)
    validation = pd.read_parquet(val_path).to_dict(orient="records")
    return test, validation
