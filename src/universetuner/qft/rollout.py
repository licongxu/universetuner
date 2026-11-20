"""Synchronize scanned Qwen parameters into MaxText's unscanned vLLM model."""


def install_qwen_sync() -> None:
    from maxtext.integration.vllm import maxtext_vllm_rollout as integration

    class QwenSampler(integration.MaxTextVllmSampler):
        def update_params(self, updated_weights, filter_types=None):
            # The upstream direct transfer intersects keys. Scanned Qwen layers
            # have different keys from the rollout layer instances.
            self.release_for_training(free_weights=True, src_state=updated_weights)
            unrolled = integration.unroll_qwen_scanned_weights(
                updated_weights, scan_axis=0, pattern_length=4,
            )
            integration.validate_direct_sync_layer_coverage(unrolled, self.transformer_state)
            return super().update_params(unrolled, filter_types)

    integration.MaxTextVllmSampler = QwenSampler
