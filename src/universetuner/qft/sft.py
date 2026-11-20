"""Run a MaxText SFT recipe with the QFT archive layout."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

from universetuner.qft.archive import ExperimentMetrics, RunArchive, bucket_path


def run_sft(args):
    from absl import logging
    from maxtext.common import metric_logger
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
    config.update(
        run_name=args.name, base_output_directory=cloud or str(args.output),
        metrics_file="", checkpoint_period=args.save_every,
        enable_checkpointing=True, gcs_metrics=False,
    )
    output.mkdir(parents=True)
    archive = RunArchive(output, f"{cloud}/{args.name}" if cloud else None, {"arguments": vars(args)})
    metrics = ExperimentMetrics(archive, policy_objective=False)
    recipe = output / "train.yml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False))
    original_metrics = metric_logger.MetricLogger.write_metrics
    original_train = train_sft.train
    original_tunix_config = train_sft.get_tunix_config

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

    logging.set_verbosity(logging.INFO)
    with (
        archive.record(),
        patch.object(metric_logger.MetricLogger, "write_metrics", write_metrics),
        patch.object(metric_logger.MetricLogger, "_write_local_run_record", write_model_stats, create=True),
        patch.object(train_sft, "train", use_local_records),
        patch.object(train_sft, "get_tunix_config", use_checkpoint_retention),
    ):
        train_sft.main(["qft", str(recipe)])
