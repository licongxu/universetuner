"""Voice-score files are found even when they sit outside the checkpoint root."""

import tempfile
import unittest
from pathlib import Path

from finetune.kept_gate import benchmark_score_artifacts


class KeptGateTest(unittest.TestCase):
    def test_a_score_outside_the_checkpoint_root_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "datasets"
            checkpoint = root / "paper_writier_checkpoints"
            repo = root / "repo"
            dataset.mkdir()
            checkpoint.mkdir()
            report = dataset / "voice_report.json"
            report.write_text('{"holdout_rows": 8, "style_auroc": 0.5}\n', encoding="utf-8")
            model = dataset / "voice_style_model.npz"
            model.write_bytes(b"npz")
            embeddings = dataset / "voice_embeddings.npz"
            embeddings.write_bytes(b"npz")
            plot = repo / "benchmark_results" / "paper_voice" / "style_probability.png"
            plot.parent.mkdir(parents=True)
            plot.write_bytes(b"png")
            marked = dataset / "other_score.md"
            marked.write_text("style_auroc stays out of the kept run\n", encoding="utf-8")
            source = repo / "benchmark" / "voice.py"
            source.parent.mkdir(parents=True)
            source.write_text('report["style_auroc"] = 1\n', encoding="utf-8")
            note = checkpoint / "heldout_check.jsonl"
            note.write_text('{"passed": true}\n', encoding="utf-8")
            found = benchmark_score_artifacts([dataset, checkpoint, repo])
            self.assertEqual(
                found,
                sorted(path.resolve() for path in (report, model, embeddings, plot, marked)),
            )
            self.assertNotIn(source.resolve(), found)
            self.assertNotIn(note.resolve(), found)

    def test_live_roots_have_no_benchmark_score(self) -> None:
        self.assertEqual(benchmark_score_artifacts(), [])
