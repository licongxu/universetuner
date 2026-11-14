"""Dense Ornith Qwen3.5 maps onto SwiGLU kernels, not MoE experts."""

import unittest

from maxtext.checkpoint_conversion.utils.param_mapping import (
    QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING,
    _qwen35_is_dense,
)


class _MaxtextConfig:
    inhomogeneous_layer_cycle_interval = 4
    weight_dtype = "bfloat16"
    use_multimodal = False


def _dense_config() -> dict:
    return {
        "text_config": {
            "num_hidden_layers": 4,
            "intermediate_size": 32,
        }
    }


def _moe_config() -> dict:
    return {
        "text_config": {
            "num_hidden_layers": 4,
            "num_experts": 8,
        }
    }


class DenseMappingTest(unittest.TestCase):
    def test_ornith_text_config_is_dense(self) -> None:
        self.assertTrue(_qwen35_is_dense(_dense_config()))
        self.assertFalse(_qwen35_is_dense(_moe_config()))

    def test_dense_layers_map_to_swiglu_and_not_experts(self) -> None:
        mapping = QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(_dense_config(), _MaxtextConfig(), scan_layers=False)
        self.assertEqual(
            mapping["params-decoder-layers_0-mlp-wi_0-kernel"],
            "model.language_model.layers.0.mlp.gate_proj.weight",
        )
        self.assertEqual(
            mapping["params-decoder-layers_0-mlp-wi_1-kernel"],
            "model.language_model.layers.0.mlp.up_proj.weight",
        )
        self.assertEqual(
            mapping["params-decoder-layers_0-mlp-wo-kernel"],
            "model.language_model.layers.0.mlp.down_proj.weight",
        )
        self.assertNotIn("params-decoder-layers_0-mlp-routed_experts-gate-kernel", mapping)
        joined = " ".join(str(value) for value in mapping.values())
        self.assertNotIn("experts", joined)
        # Layer 3 of a 4-cycle is full attention. Layer 0 is linear attention.
        self.assertIn("self_attn.q_proj", mapping["params-decoder-layers_3-attention-attention-query-kernel"])
        self.assertIn("linear_attn.in_proj_qkv", str(mapping["params-decoder-layers_0-attention-in_proj_qkvz-kernel"]))

    def test_moe_mapping_still_names_experts(self) -> None:
        mapping = QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(_moe_config(), _MaxtextConfig(), scan_layers=False)
        self.assertIn("experts.gate_up_proj", mapping[
            (
                "params-decoder-layers_0-mlp-routed_experts-wi_0",
                "params-decoder-layers_0-mlp-routed_experts-wi_1",
            )
        ])
        self.assertNotIn("params-decoder-layers_0-mlp-wi_0-kernel", mapping)


if __name__ == "__main__":
    unittest.main()
