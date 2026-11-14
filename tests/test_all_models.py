"""Every MaxText model name can be planned, with that architecture's LoRA modules."""

import tempfile
import unittest
from pathlib import Path

from universetuner.setup.job import LocalModel, TrainingData, plan_sft
from universetuner.setup.paths import StorageError
from universetuner.setup.targets import ParameterScope, matches, resolve_scope, supported_model_names


_EXPECTED = {
    "llama3.1-8b": "self_attention/(query|key|value|out)",
    "qwen3-4b": "self_attention/(query|key|value|out)",
    "mistral-7b": "attention/(query|key|value|out)",
    "deepseek2-16b": "moe_stack",
    "gemma2-9b": "self_attention_local",
    "gemma3-4b": "gate|up|down",
    "gemma4-31b": "mlp/.*(wi_0|wi_1|wo)",
    "olmo3-7b": "attention/(query|key|value|out)",
    "gpt3-6b": "qkv_proj",
    "gpt-oss-20b": "GptOssAttention",
}


def _model(root: Path, name: str) -> LocalModel:
    return LocalModel(name, str(root / "hf"), str(root / "checkpoint"))


class AllModelsTest(unittest.TestCase):
    def test_every_maxtext_model_gets_an_sft_plan(self) -> None:
        names = supported_model_names()
        self.assertIn("gemma4-e2b", names)
        self.assertGreater(len(names), 40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in sorted(names):
                plan = plan_sft(
                    _model(root, name),
                    TrainingData(path="gs://bucket/train.jsonl"),
                    str(root / "job"),
                    allowed_roots=(tmp,),
                )
                self.assertIn(f'model_name: "{name}"', plan.config_text)
                self.assertIn("train_sft", plan.command[2])

    def test_lora_uses_each_architecture_module_path(self) -> None:
        for name, fragment in _EXPECTED.items():
            spec = resolve_scope(name, ParameterScope(mode="lora"))
            self.assertIn(fragment, spec.lora_module_path or "", name)

    def test_qwen_ffn_does_not_select_attention(self) -> None:
        spec = resolve_scope("qwen3-8b", ParameterScope(mode="lora", parts=("ffn",)))
        pattern = spec.lora_module_path or ""
        self.assertTrue(matches(pattern, "decoder/layers/0/mlp/wi_0/kernel"))
        self.assertFalse(matches(pattern, "decoder/layers/0/self_attention/query/kernel"))

    def test_mistral_attention_uses_its_module_name(self) -> None:
        spec = resolve_scope("mistral-7b", ParameterScope(mode="full", parts=("attention",)))
        pattern = spec.trainable_parameters_mask[0]
        self.assertTrue(matches(pattern, "decoder/layers/0/attention/query/kernel"))
        self.assertFalse(matches(pattern, "decoder/layers/0/mlp/wi_0/kernel"))

    def test_unknown_model_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(StorageError) as caught:
                plan_sft(
                    _model(root, "not-a-maxtext-model"),
                    TrainingData(path="gs://bucket/train.jsonl"),
                    str(root / "job"),
                    allowed_roots=(tmp,),
                )
        self.assertIn("Unknown MaxText model", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
