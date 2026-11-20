"""Run a MaxText SFT recipe with the QFT archive layout."""

from dataclasses import replace
import functools
from pathlib import Path
from unittest.mock import patch

import yaml

from universetuner.qft.archive import ExperimentMetrics, RunArchive, bucket_path


def _expand_path(value, replacements: dict[str, str]):
    if not isinstance(value, str):
        return value
    for token, replacement in replacements.items():
        value = value.replace(token, replacement)
    return value


def resolve_sft_config(config: dict, args) -> dict:
    """Resolve portable placeholders and CLI overrides in a MaxText SFT YAML."""
    replacements = {
        "${QFT_DATA_ROOT}": str(args.data_root),
        "${QFT_MAXTEXT}": str(args.maxtext),
        "${QFT_MODEL}": str(args.model),
        "${QFT_BASE_CHECKPOINT}": str(args.checkpoint),
    }
    resolved = {k: _expand_path(v, replacements) for k, v in config.items()}
    if not resolved.get("base_config"):
        resolved["base_config"] = str(args.maxtext / "src/maxtext/configs/post_train/sft.yml")
    if not resolved.get("tokenizer_path"):
        resolved["tokenizer_path"] = str(args.model)
    if not resolved.get("load_parameters_path"):
        resolved["load_parameters_path"] = str(args.checkpoint)
    if getattr(args, "steps", None) is not None:
        resolved["steps"] = args.steps
    if getattr(args, "learning_rate", None) is not None:
        resolved["learning_rate"] = args.learning_rate
    if getattr(args, "grad_accum", None) is not None:
        resolved["gradient_accumulation_steps"] = args.grad_accum
    if getattr(args, "eval_every", None) is not None:
        resolved["eval_interval"] = args.eval_every
    return resolved


def run_sft(args):
    from absl import logging
    from flax import nnx
    import jax
    from jax.interpreters import pxla
    from maxtext.common import metric_logger
    from maxtext.models import qwen3, qwen3_5
    from maxtext.trainers.post_train.sft import train_sft

    output = args.output / args.name
    cloud = None if args.local_only else args.archive.rstrip("/")
    if cloud:
        bucket_path(cloud)
    config = yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict):
        raise ValueError("Expected a MaxText SFT YAML mapping")
    if config.get("hf_access_token"):
        raise ValueError("Use local data files in an archived SFT recipe")
    config = resolve_sft_config(config, args)
    config.update(
        run_name=args.name, base_output_directory=cloud or str(args.output),
        metrics_file="", checkpoint_period=args.save_every,
        enable_checkpointing=not getattr(args, "no_checkpoints", False), gcs_metrics=False,
    )
    output.mkdir(parents=True)
    archive = RunArchive(output, f"{cloud}/{args.name}" if cloud else None, {"arguments": vars(args)})
    metrics = ExperimentMetrics(archive, policy_objective=False)
    recipe = output / "train.yml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False))
    original_metrics = metric_logger.MetricLogger.write_metrics
    original_train = train_sft.train
    original_tunix_config = train_sft.get_tunix_config
    original_gdn_rule = qwen3.jax_chunk_gated_delta_rule
    original_block_call = qwen3_5.Qwen3_5ScannableBlock.__call__

    def write_metrics(logger, step_metrics, step, metric_type="train"):
        original_metrics(logger, step_metrics, step, metric_type)
        if not step_metrics:
            return
        for name, value in step_metrics.get("scalar", {}).items():
            source, separator, metric = name.partition("/")
            metrics.log(source if separator else "sft", metric or source, value, metric_type, step)
        for source, group in step_metrics.get("scalars", {}).items():
            for name, value in group.items():
                metrics.log(source, name, value, metric_type, step)
        if metric_type == "train" and step % args.save_every == 0:
            archive.publish()

    def use_local_records(resolved, *train_args, **kwargs):
        resolved.tensorboard_dir = str(output / "tensorboard")
        archive.upload(archive.write_json("resolved-config.json", resolved.model_dump(
            mode="json", exclude={"hf_access_token"},
        )))
        for split, filename in (("train", resolved.hf_train_files), ("eval", resolved.hf_eval_files)):
            if filename and not filename.startswith("gs://"):
                path = Path(filename)
                if path.is_file():
                    archive.upload(path, name=f"inputs/{split}/{path.name}")
        return original_train(resolved, *train_args, **kwargs)

    def write_model_stats(logger, num_model_parameters):
        archive.upload(archive.write_json("model-stats.json", {"num_model_parameters": num_model_parameters}))

    def use_checkpoint_retention(resolved):
        training = original_tunix_config(resolved)
        options = replace(training.checkpointing_options, max_to_keep=resolved.steps + 1)
        return replace(training, checkpointing_options=options)

    def checkpointed_gdn_rule(*gdn_args, **gdn_kwargs):
        """Checkpoint the per-chunk GDN scan body so 32K fits in 32 GB HBM."""
        orig_scan = qwen3.lax.scan

        def _ckpt_scan(fn, init, xs, *sargs, **skwargs):
            return orig_scan(jax.checkpoint(fn), init, xs, *sargs, **skwargs)

        qwen3.lax.scan = _ckpt_scan
        try:
            return original_gdn_rule(*gdn_args, **gdn_kwargs)
        finally:
            qwen3.lax.scan = orig_scan

    def remat_block_call(
        self,
        carry,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        previous_chunk=None,
        slot=None,
        kv_cache=None,
        attention_metadata=None,
        forced_routed_experts=None,
    ):
        """Remat each sub-layer in the 4-layer Qwen3.5 block during training."""
        if kv_cache is not None or self.config.remat_policy == "none":
            return original_block_call(
                self, carry, decoder_segment_ids, decoder_positions,
                deterministic, model_mode, previous_chunk, slot,
                kv_cache, attention_metadata, forced_routed_experts,
            )
        x = carry

        @nnx.remat
        def _run_layer(layer, h, seg_ids, pos, fre):
            out, _ = layer(
                h, seg_ids, pos, deterministic, model_mode,
                previous_chunk, slot, kv_cache=None,
                attention_metadata=attention_metadata,
                forced_routed_experts=fre,
            )
            return out

        for i in range(self.config.inhomogeneous_layer_cycle_interval):
            layer = getattr(self, f"layer_{i}")
            fre = forced_routed_experts[i] if forced_routed_experts is not None else None
            x = _run_layer(layer, x, decoder_segment_ids, decoder_positions, fre)
        return x, None

    def jit_train_and_eval_step(self, skip_jit: bool = False, cache_nnx_graph: bool = False):
        """Donate model, optimizer and grad_accumulator so 1-chip 32 GB HBM fits."""
        train_step = self.create_train_step_fn()
        eval_step = self.create_eval_step_fn()
        if skip_jit:
            return train_step, eval_step

        if self._jitted_train_step_fn is None:
            self._shard_optimizer(pxla.thread_resources.env.physical_mesh)
            has_accum = hasattr(self, "grad_accumulator")
            donate = ("model", "optimizer", "grad_accumulator") if has_accum else ("model", "optimizer")
            self._jitted_train_step_fn = nnx.jit(train_step, donate_argnames=donate)
            self._jitted_eval_step_fn = nnx.jit(eval_step)

            def maybe_cache_and_partial(fn, *fn_args):
                if cache_nnx_graph:
                    return functools.partial(nnx.cached_partial(fn, *fn_args))
                return functools.partial(fn, *fn_args)

            train_args = (self.model, self.optimizer, self.grad_accumulator) if has_accum else (self.model, self.optimizer)
            self._jitted_train_step_fn = maybe_cache_and_partial(self._jitted_train_step_fn, *train_args)
            self._jitted_eval_step_fn = maybe_cache_and_partial(self._jitted_eval_step_fn, self.model)
        return self._jitted_train_step_fn, self._jitted_eval_step_fn

    logging.set_verbosity(logging.INFO)
    with (
        archive.record(),
        patch.object(metric_logger.MetricLogger, "write_metrics", write_metrics),
        patch.object(metric_logger.MetricLogger, "_write_local_run_record", write_model_stats, create=True),
        patch.object(train_sft, "train", use_local_records),
        patch.object(train_sft, "get_tunix_config", use_checkpoint_retention),
        patch.object(train_sft.MaxTextPeftTrainer, "jit_train_and_eval_step", jit_train_and_eval_step),
        patch.object(qwen3, "jax_chunk_gated_delta_rule", checkpointed_gdn_rule),
        patch.object(qwen3_5.Qwen3_5ScannableBlock, "__call__", remat_block_call),
    ):
        train_sft.main(["qft", str(recipe)])
