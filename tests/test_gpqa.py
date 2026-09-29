"""Checks that do not call the model or read the GPQA file."""

import random
import unittest

import pandas as pd

from benchmark.gpqa import build_example
from benchmark.scoring import extract_letter


def _row() -> pd.Series:
    return pd.Series(
        {
            "Record ID": "rec-test",
            "High-level domain": "Chemistry",
            "Question": "Which label is the designated correct choice?",
            "Correct Answer": "correct-choice",
            "Incorrect Answer 1": "wrong-one",
            "Incorrect Answer 2": "wrong-two",
            "Incorrect Answer 3": "wrong-three",
        }
    )


class ExtractLetterTest(unittest.TestCase):
    def test_uses_the_last_answer_line(self) -> None:
        text = "Maybe A.\nAnswer: B\nThen later Answer: C"
        self.assertEqual(extract_letter(text), "C")

    def test_falls_back_to_a_trailing_letter(self) -> None:
        self.assertEqual(extract_letter("I think the choice is D."), "D")

    def test_returns_none_when_no_letter_is_present(self) -> None:
        self.assertIsNone(extract_letter("no choice here"))


class BuildExampleTest(unittest.TestCase):
    def test_gold_letter_points_at_the_correct_choice(self) -> None:
        example = build_example(_row(), seed=0)
        lines = {
            line[0]: line[3:]
            for line in example.prompt.splitlines()
            if line[:2] in {"A)", "B)", "C)", "D)"}
        }
        self.assertEqual(lines[example.gold], "correct-choice")
        self.assertEqual(set(lines.values()), {
            "correct-choice",
            "wrong-one",
            "wrong-two",
            "wrong-three",
        })

    def test_shuffle_is_stable_for_a_seed(self) -> None:
        first = build_example(_row(), seed=7)
        second = build_example(_row(), seed=7)
        self.assertEqual(first.gold, second.gold)
        self.assertEqual(first.prompt, second.prompt)
        self.assertNotEqual(first.gold, build_example(_row(), seed=8).gold or first.gold)
        random.seed(0)


if __name__ == "__main__":
    unittest.main()
