"""MMLU-Pro prompt checks. These do not call the model or read the dataset."""

import unittest

from benchmark.mmlu_pro import build_prompt, extract_mmlu_pro_letter, visible_options


def _row(question_id: int, category: str, answer: str, question: str) -> dict:
    options = [f"opt-{letter}" for letter in "ABCDEFGHIJ"]
    index = "ABCDEFGHIJ".index(answer)
    return {
        "question_id": question_id,
        "question": question,
        "options": options,
        "answer": answer,
        "answer_index": index,
        "cot_content": f"A: Let's think step by step. Because of {question}. The answer is ({answer}).",
        "category": category,
    }


class ExtractTest(unittest.TestCase):
    def test_uses_the_last_answer_is_letter(self) -> None:
        text = "the answer is (B)\nWait, the answer is (J)."
        self.assertEqual(extract_mmlu_pro_letter(text), "J")

    def test_returns_none_when_the_phrase_is_missing(self) -> None:
        self.assertIsNone(extract_mmlu_pro_letter("I choose option A."))


class PromptTest(unittest.TestCase):
    def test_five_shots_keep_the_test_answer_out_of_the_prompt(self) -> None:
        validation = [_row(index, "physics", "C", f"shot {index}") for index in range(5)]
        test = _row(99, "physics", "F", "the held out question")
        example = build_prompt(test, validation, k=5)
        self.assertEqual(example.gold, "F")
        self.assertIn("about physics.", example.prompt)
        self.assertEqual(example.prompt.count("The answer is (C)"), 5)
        self.assertNotIn("The answer is (F)", example.prompt)
        self.assertNotIn("the held out question", example.prompt.split("Answer: Let's think step by step.")[-1])
        self.assertTrue(example.prompt.endswith("Answer: Let's think step by step."))

    def test_trailing_na_does_not_shift_the_gold_letter(self) -> None:
        self.assertEqual(visible_options(["yes", "no", "N/A", "N/A"]), ["yes", "no"])
        self.assertEqual(visible_options(["yes", "N/A", "no"]), ["yes", "N/A", "no"])
