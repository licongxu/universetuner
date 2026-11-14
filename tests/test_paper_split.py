"""The paragraph split keeps every paper on one side."""

import tempfile
import unittest
from pathlib import Path

from finetune.paper_split import choose_holdout, split_rows, write_config
from finetune.papers import format_paper_paragraph, format_paper_paragraph_carry


def _row(pdf: str, paragraph: str = "The measured flux is 1.2 mJy.") -> dict:
    return {
        "pdf": pdf,
        "section": "results",
        "input_style": "contextual",
        "prev_context": "Earlier work measured the field.",
        "paragraph": paragraph,
        "ai_slop_paragraph": "It is important to note the flux.",
        "thinking_chain": "<think>copy the paragraph</think>",
        "structured_notes": {
            "task_instruction": "State the measurement.",
            "purpose": "Report the flux.",
            "core_claims": ["The flux is 1.2 mJy."],
            "facts_and_numbers": ["1.2 mJy"],
            "conditions_and_limitations": [],
            "equations": "",
            "citations": ["Smith 2019"],
            "source_issues": "ignore this",
        },
    }


class SplitTest(unittest.TestCase):
    def test_holdout_lands_on_the_near_side_of_the_target(self) -> None:
        papers = {"a": 400, "b": 400, "c": 700, "d": 200}
        chosen = choose_holdout(papers, target=1000, seed=0)
        total = sum(papers[paper] for paper in chosen)
        self.assertEqual(total, 1000)
        self.assertNotIn("c", chosen)

    def test_a_paper_does_not_cross_the_split(self) -> None:
        rows = [_row("a")] * 3 + [_row("b")] * 5 + [_row("c")] * 4
        train, benchmark, manifest = split_rows(rows, target=5, seed=1)
        train_papers = {row["pdf"] for row in train}
        benchmark_papers = {row["pdf"] for row in benchmark}
        self.assertTrue(train_papers.isdisjoint(benchmark_papers))
        self.assertEqual(len(train) + len(benchmark), len(rows))
        self.assertEqual(manifest["benchmark_rows"], len(benchmark))
        self.assertLessEqual(abs(len(benchmark) - 5), abs(len(train) - 5))

    def test_prompt_uses_the_notes_and_not_the_rejected_text(self) -> None:
        formatted = format_paper_paragraph(_row("a", paragraph="Alpha Centauri is unresolved."))
        user = formatted["messages"][0]["content"]
        assistant = formatted["messages"][1]["content"]
        self.assertIn("1.2 mJy", user)
        self.assertIn("Smith 2019", user)
        self.assertIn("Earlier work measured the field.", user)
        self.assertNotIn("Alpha Centauri", user)
        self.assertNotIn("important to note", user)
        self.assertNotIn("<think>", user)
        self.assertNotIn("ignore this", user)
        self.assertEqual(assistant, "Alpha Centauri is unresolved.")

    def test_carry_target_states_note_numbers_without_changing_the_prompt(self) -> None:
        row = _row("a", paragraph="Alpha Centauri is unresolved.")
        plain = format_paper_paragraph(row)
        carried = format_paper_paragraph_carry(row)
        self.assertEqual(carried["messages"][0]["content"], "You are a helpful assistant.")
        self.assertEqual(carried["messages"][1]["content"], plain["messages"][0]["content"])
        assistant = carried["messages"][2]["content"]
        self.assertTrue(assistant.endswith("Alpha Centauri is unresolved."))
        self.assertIn("\n1.2\n", assistant)
        self.assertIn("\nSmith 2019\n", assistant)
        self.assertNotIn("\n2019\n", assistant)
        self.assertNotIn("Alpha Centauri", carried["messages"][1]["content"])
        self.assertNotIn("important to note", assistant)

    def test_config_does_not_name_the_benchmark_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sft.yml"
            train = Path("/mnt/data/datasets/ornith-paper/train.jsonl")
            write_config(9000, train_path=train, out_path=path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("hf_train_files: /mnt/data/datasets/ornith-paper/train.jsonl", text)
        self.assertIn("hf_eval_files: ''", text)
        self.assertIn("eval_interval: -1", text)
        self.assertIn("steps: 9000", text)
        self.assertIn("enable_lora: true", text)
        self.assertIn("lora_rank: 16", text)
        self.assertIn("lora_weight_qtype: nf4", text)
        self.assertIn("lora_tile_size: 64", text)
        self.assertIn("model_name: qwen3.5-9b", text)
        self.assertNotIn("hf_train_files: /mnt/data/datasets/ornith-paper/benchmark.jsonl", text)
        self.assertNotIn("hf_eval_files: /mnt/data/datasets/ornith-paper/benchmark.jsonl", text)
