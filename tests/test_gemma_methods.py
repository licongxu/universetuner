"""Gemma 4 E2B plans for full SFT, LoRA, DPO, ORPO, GRPO, and GSPO."""

import tempfile
import unittest
from pathlib import Path

from universetuner.setup import ParameterScope, plan_dpo, plan_grpo, plan_gspo, plan_orpo, plan_ppo, plan_sft
from universetuner.setup.job import LocalModel, TrainingData
from universetuner.setup.paths import StorageError
from universetuner.setup.targets import GEMMA4_LORA_ALL, matches, resolve_scope

_ATTENTION = "decoder/layers/layers_0/self_attention/query/kernel"
_FFN = "decoder/layers/layers_0/mlp/wi_0/kernel"
_NORM = "decoder/layers/layers_0/pre_ffw_norm/scale"
_EMBEDDING = "token_embedder/embedding"
_MAXTEXT_LORA = Path.home() / "software/maxtext/src/maxtext/configs/post_train/lora_module_path.yml"


def _gemma(root: Path) -> LocalModel:
    return LocalModel(
        model_name="gemma4-e2b",
        hf_path=str(root / "gemma-4-E2B-it"),
        checkpoint=str(root / "converted" / "0" / "items"),
    )


class GemmaScopeTest(unittest.TestCase):
    def test_lora_default_is_the_maxtext_gemma4_regex(self) -> None:
        spec = resolve_scope("gemma4-e2b", ParameterScope(mode="lora"))
        self.assertEqual(spec.lora_module_path, GEMMA4_LORA_ALL)
        self.assertIn(GEMMA4_LORA_ALL, _MAXTEXT_LORA.read_text(encoding="utf-8"))
        self.assertTrue(matches(spec.lora_module_path or "", _ATTENTION))
        self.assertTrue(matches(spec.lora_module_path or "", _FFN))
        self.assertFalse(matches(spec.lora_module_path or "", _EMBEDDING))

    def test_named_parts_select_ffn_attention_or_the_block(self) -> None:
        ffn = resolve_scope("gemma4-e2b", ParameterScope(mode="full", parts=("ffn",)))
        attention = resolve_scope("gemma4-e2b", ParameterScope(mode="lora", parts=("attention",)))
        block = resolve_scope("gemma4-e2b", ParameterScope(mode="full", parts=("block",)))
        ffn_pattern = ffn.trainable_parameters_mask[0]
        attention_pattern = attention.lora_module_path or ""
        block_pattern = block.trainable_parameters_mask[0]
        self.assertTrue(matches(ffn_pattern, _FFN))
        self.assertFalse(matches(ffn_pattern, _ATTENTION))
        self.assertTrue(matches(attention_pattern, _ATTENTION))
        self.assertFalse(matches(attention_pattern, _FFN))
        self.assertTrue(matches(block_pattern, _ATTENTION))
        self.assertTrue(matches(block_pattern, _FFN))
        self.assertTrue(matches(block_pattern, _NORM))
        self.assertFalse(matches(block_pattern, _EMBEDDING))

    def test_custom_pattern_matches_an_unlisted_module(self) -> None:
        spec = resolve_scope("gemma4-e2b", ParameterScope(mode="full", pattern=r"experimental_block/custom_proj"))
        self.assertTrue(matches(spec.trainable_parameters_mask[0], "decoder/experimental_block/custom_proj/kernel"))
        self.assertFalse(matches(spec.trainable_parameters_mask[0], _FFN))

    def test_lora_rejects_norm_without_a_custom_pattern(self) -> None:
        with self.assertRaises(StorageError):
            resolve_scope("gemma4-e2b", ParameterScope(mode="lora", parts=("norm",)))

    def test_unknown_part_is_rejected(self) -> None:
        with self.assertRaises(StorageError):
            resolve_scope("gemma4-e2b", ParameterScope(parts=("router",)))  # type: ignore[arg-type]


class GemmaJobTest(unittest.TestCase):
    def _plan(self, method: str, data: str, **kwargs: object):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planner = {
                "sft": plan_sft,
                "dpo": plan_dpo,
                "orpo": plan_orpo,
                "grpo": plan_grpo,
                "gspo": plan_gspo,
            }[method]
            return planner(_gemma(root), TrainingData(path=data), str(root / "job"), allowed_roots=(tmp,), **kwargs)

    def test_full_sft_trains_every_parameter(self) -> None:
        plan = self._plan("sft", "gs://bucket/gemma-sft.jsonl")
        self.assertIn("e2b_fullft.yml", plan.config_text)
        self.assertIn("enable_lora: false", plan.config_text)
        self.assertNotIn("trainable_parameters_mask", plan.config_text)
        self.assertIn("scan_layers: false", plan.config_text)
        self.assertIn("train_sft", plan.command[2])
        self.assertIn("Every parameter is trainable", " ".join(plan.notes))

    def test_lora_sft_on_the_ffn(self) -> None:
        plan = self._plan("sft", "gs://bucket/gemma-sft.jsonl", scope=ParameterScope(mode="lora", parts=("ffn",), lora_rank=4))
        self.assertIn("enable_lora: true", plan.config_text)
        self.assertIn("lora_rank: 4", plan.config_text)
        self.assertIn("mlp/.*(wi_0|wi_1|wo)", plan.config_text)
        self.assertNotIn("self_attention/(query|key|value|out)", plan.config_text.split("lora_module_path:", 1)[1])

    def test_dpo_and_orpo_use_preference_pairs(self) -> None:
        dpo = self._plan("dpo", "gs://bucket/gemma-pref.jsonl")
        orpo = self._plan("orpo", "gs://bucket/gemma-pref.jsonl", scope=ParameterScope(mode="lora", parts=("attention",)))
        self.assertIn("train_dpo", dpo.command[2])
        self.assertIn("use_dpo: true", dpo.config_text)
        self.assertIn('algo: "dpo"', dpo.config_text)
        self.assertIn('"chosen"', dpo.config_text)
        self.assertIn("packing: false", dpo.config_text)
        self.assertIn('algo: "orpo"', orpo.config_text)
        self.assertIn("enable_lora: true", orpo.config_text)

    def test_grpo_and_gspo_use_the_rollout_trainer(self) -> None:
        grpo = self._plan(
            "grpo",
            "gs://bucket/gemma-rl.parquet",
            scope=ParameterScope(mode="full", parts=("block",)),
        )
        gspo = self._plan("gspo", "gs://bucket/gemma-rl.parquet")
        self.assertIn("train_rl", grpo.command[2])
        self.assertIn('loss_algo: "grpo"', grpo.config_text)
        self.assertIn("trainable_parameters_mask", grpo.config_text)
        self.assertIn("scan_layers: false", grpo.config_text)
        self.assertIn('loss_algo: "gspo-token"', gspo.config_text)
        self.assertIn("post_train/rl.yml", gspo.config_text)
        with self.assertRaises(StorageError):
            self._plan("gspo", "gs://bucket/gemma-rl.jsonl")

    def test_ppo_is_not_launched(self) -> None:
        with self.assertRaises(StorageError) as caught:
            plan_ppo()
        self.assertIn("PPO", str(caught.exception))
        self.assertIn("GRPO", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
