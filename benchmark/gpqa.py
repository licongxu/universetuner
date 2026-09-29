"""GPQA Diamond items: shuffle choices, then ask for a final letter."""

from dataclasses import dataclass
import random

import pandas as pd

PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{question}

A) {a}
B) {b}
C) {c}
D) {d}
""".strip()

LETTERS = "ABCD"


@dataclass(frozen=True)
class GPQAExample:
    """One shuffled question. The prompt is sent to the model and is not a result field."""

    record_id: str
    domain: str
    prompt: str
    gold: str


def build_example(row: pd.Series, seed: int) -> GPQAExample:
    """Shuffle the four choices. The CSV stores the correct one in its own column."""
    labeled = [("correct", row["Correct Answer"])] + [
        ("incorrect", row[f"Incorrect Answer {i}"]) for i in (1, 2, 3)
    ]
    random.Random(seed).shuffle(labeled)
    gold_index = next(i for i, (kind, _) in enumerate(labeled) if kind == "correct")
    choices = {LETTERS[i]: choice for i, (_, choice) in enumerate(labeled)}
    prompt = PROMPT.format(
        question=row["Question"],
        a=choices["A"],
        b=choices["B"],
        c=choices["C"],
        d=choices["D"],
    )
    return GPQAExample(
        record_id=str(row["Record ID"]),
        domain=str(row["High-level domain"]).strip(),
        prompt=prompt,
        gold=LETTERS[gold_index],
    )
