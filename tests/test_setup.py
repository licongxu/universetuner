"""Checks for the SFT and GRPO job planner. No TPU and no dataset download."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from universetuner.setup.job import LocalModel, TrainingData, plan_grpo, plan_sft
from universetuner.setup.paths import StorageError


def _model(root: Path) -> LocalModel:
    weights = root / "model"
    checkpoint = root / "checkpoint" / "0" / "items"
    weights.mkdir()
    checkpoint.mkdir(parents=True)
    return LocalModel(model_name="gemma4-e2b", hf_path=str(weights), checkpoint=str(checkpoint))


class StorageTest(unittest.TestCase):
    def test_home_dataset_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(StorageError) as caught:
                plan_sft(
                    _model(root),
                    TrainingData(path="/home/ext_andyxlcnb_gmail_com/llm_dataset/finetune/train.jsonl"),
                    str(root / "job"),
                    allowed_roots=(tmp,),
                )
            self.assertIn("outside", str(caught.exception))

    def test_gcs_dataset_is_kept_as_a_uri(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_sft(
                _model(root),
                TrainingData(path="gs://bucket/annotations.jsonl"),
                str(root / "job"),
                allowed_roots=(tmp,),
            )
        self.assertIn("gs://bucket/annotations.jsonl", plan.config_text)
        self.assertIn("hf_path: \"json\"", plan.config_text)

    def test_symlink_onto_the_allowed_root_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "link-parent"
            outside.mkdir()
            target = root / "data.jsonl"
            target.write_text("{}\n", encoding="utf-8")
            link = outside / "data.jsonl"
            link.symlink_to(target)
            plan = plan_sft(
                _model(root),
                TrainingData(path=str(link)),
                str(root / "job"),
                allowed_roots=(tmp,),
            )
        self.assertIn(str(link), plan.config_text)


class SftPlanTest(unittest.TestCase):
    def test_gemma_uses_the_one_chip_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_sft(
                _model(root),
                TrainingData(path="gs://bucket/train.jsonl", formatting_func="finetune.openthoughts.format_openthoughts"),
                str(root / "job"),
                steps=10,
                allowed_roots=(tmp,),
            )
        self.assertIn("e2b_fullft.yml", plan.config_text)
        self.assertIn("formatting_func_path:", plan.config_text)
        self.assertIn("steps: 10", plan.config_text)
        self.assertTrue(plan.command[-1].endswith("sft.yml"))
        self.assertIn("train_sft", plan.command[2])

    def test_other_models_use_the_maxtext_sft_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _model(root)
            model = LocalModel("qwen3-0.6b", model.hf_path, model.checkpoint)
            plan = plan_sft(
                model,
                TrainingData(path=str(root / "train.parquet"), file_format="parquet"),
                str(root / "job"),
                allowed_roots=(tmp,),
            )
        self.assertIn("post_train/sft.yml", plan.config_text)
        self.assertIn("hf_path: \"parquet\"", plan.config_text)

    def test_write_puts_the_config_on_the_allowed_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_sft(
                _model(root),
                TrainingData(path="gs://bucket/train.jsonl"),
                str(root / "job"),
                allowed_roots=(tmp,),
            )
            written = plan.write(allowed_roots=(tmp,))
            text = (written / "sft.yml").read_text(encoding="utf-8")
        self.assertEqual(text, plan.config_text)
        self.assertFalse((written / "process_data.py").exists())


class GrpoPlanTest(unittest.TestCase):
    def test_jsonl_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(StorageError):
                plan_grpo(
                    _model(root),
                    TrainingData(path="gs://bucket/train.jsonl"),
                    str(root / "job"),
                    allowed_roots=(tmp,),
                )

    def test_parquet_processor_maps_the_named_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_grpo(
                _model(root),
                TrainingData(path="gs://bucket/train.parquet", prompt_column="question", answer_column="solution"),
                str(root / "job"),
                steps=4,
                allowed_roots=(tmp,),
            )
            written = plan.write(allowed_roots=(tmp,))
            namespace: dict[str, object] = {}
            exec((written / "process_data.py").read_text(encoding="utf-8"), namespace)  # noqa: S102

            class _Tokenizer:
                def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                    del tokenize, add_generation_prompt
                    return messages[0]["content"] + "?"

            process_data = namespace["process_data"]
            assert callable(process_data)
            row = process_data("local", _Tokenizer(), {}, None, {"question": "1+1", "solution": "2"})
            self.assertTrue((written / "grpo.yml").is_file())
        self.assertEqual(row["prompts"], "1+1?")
        self.assertEqual(row["question"], "1+1")
        self.assertEqual(json.loads(row["answer"]), ["2"])
        self.assertIn("num_batches: 4", plan.config_text)
        self.assertIn("train_rl", plan.command[2])
        self.assertIn("post_train/rl.yml", plan.config_text)



class CommandEnvTest(unittest.TestCase):
    def test_pythonpath_includes_maxtext_and_this_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = plan_sft(
                _model(root),
                TrainingData(path="gs://bucket/train.jsonl"),
                str(root / "job"),
                allowed_roots=(tmp,),
            )
        self.assertIn(os.path.join("software", "maxtext", "src"), plan.env["PYTHONPATH"])
        self.assertIn("universetuner", plan.env["PYTHONPATH"])


if __name__ == "__main__":
    unittest.main()
