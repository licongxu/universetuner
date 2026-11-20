"""Build and launch synchronous GRPO and OPSD jobs with MaxText/Tunix."""

from dataclasses import replace
import json
import os
from pathlib import Path
from unittest.mock import patch

import yaml

from universetuner.qft import data
from universetuner.qft.archive import ExperimentMetrics, RunArchive, bucket_path
from universetuner.qft.model import MODEL_NAME

MODULE = Path(__file__).resolve().parent


def make_config(args, chips: int, train_file: Path) -> dict:
    cloud = None if args.local_only else args.archive.rstrip("/")
    if cloud:
        bucket_path(cloud)
    tp = args.tp if args.tp is not None else min(chips, 4)
    if tp not in (1, 2, 4) or chips % tp:
        raise ValueError(f"Tensor parallelism must be 1, 2 or 4 and divide the chip count ({chips})")
    replicas = chips // tp
    if args.batch_size % replicas:
        raise ValueError(f"Prompt batch size must be divisible by the {replicas} rollout replicas")
    if args.max_prompt % 64 or args.max_completion % 64:
        raise ValueError("Prompt and completion limits must be multiples of 64")
    default_hbm = {1: 0.55, 2: 0.48}.get(chips, 0.35)
    hbm_fraction = args.rollout_hbm if args.rollout_hbm is not None else default_hbm
    kl = 0.0
    if args.method == "grpo":
        kl = args.kl if args.kl is not None else (0.0 if chips == 1 else 0.04)
    if not 0 < hbm_fraction < 1:
        raise ValueError("Rollout HBM fraction must be between zero and one")
    if args.method == "grpo" and (args.generations < 2 or kl < 0):
        raise ValueError("GRPO requires at least two generations and a nonnegative KL weight")

    engine = {
        "model_name": MODEL_NAME,
        "model_call_mode": "inference",
        "weight_dtype": "bfloat16",
        "scan_layers": False,
        "param_scan_axis": 0,
        "use_multimodal": False,
        "enable_dp_attention": replicas > 1,
        "allow_split_physical_axes": True,
        "log_config": False,
    }
    return {
        "base_config": str(args.maxtext / "src/maxtext/configs/post_train/rl.yml"),
        "run_name": args.name,
        "model_name": MODEL_NAME,
        "tokenizer_path": str(args.model),
        "load_parameters_path": str(args.checkpoint),
        "base_output_directory": cloud or str(args.output),
        "tensorboard_dir": str(args.output / args.name / "tensorboard"),
        "log_config": False,
        "use_pathways": args.pathways,
        "chips_per_vm": chips,
        "trainer_devices_fraction": 1.0,
        "sampler_devices_fraction": 1.0,
        "scan_layers": True,
        "param_scan_axis": 0,
        "use_multimodal": False,
        "dtype": "bfloat16",
        "weight_dtype": "bfloat16",
        "grad_dtype": "bfloat16",
        "mu_dtype": "bfloat16",
        "remat_policy": "full",
        "attention": "dot_product",
        "ici_fsdp_parallelism": replicas,
        "ici_tensor_parallelism": tp,
        "rollout_tensor_parallelism": tp,
        "rollout_data_parallelism": replicas,
        "enable_dp_attention": replicas > 1,
        "vllm_hf_overrides": {"architectures": ["MaxTextForCausalLM"]},
        "vllm_additional_config": {"maxtext_config": engine},
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "hbm_utilization_vllm": hbm_fraction,
        "max_num_seqs": args.batch_size * (args.generations if args.method == "grpo" else 1),
        "max_num_batched_tokens": args.max_prompt + args.max_completion,
        "max_target_length": args.max_prompt + args.max_completion,
        "max_prefill_predict_length": args.max_prompt,
        "decode_sampling_temperature": args.temperature,
        "decode_sampling_nucleus_p": 1.0,
        "decode_sampling_top_k": 0,
        "batch_size": args.batch_size,
        "num_batches": args.steps,
        "num_epoch": 1,
        "num_test_batches": 0,
        "num_vocab_tiling": 1,
        "enable_checkpointing": not args.no_checkpoints,
        "checkpoint_period": args.save_every,
        "max_num_checkpoints_to_keep": args.steps + 1,
        "checkpoint_storage_use_ocdbt": True,
        "checkpoint_storage_use_zarr3": True,
        "load_checkpoint_only_once": False,
        "dataset_name": "local",
        "hf_train_files": str(train_file),
        "train_split": "train",
        "dataset_processor_path": str(MODULE / ("opsd_data.py" if args.method == "opsd" else "data.py")),
        "reward_functions_path": str(MODULE / "reward.py") if args.method == "grpo" else "",
        "reward_functions": "qft_reward" if args.method == "grpo" else "",
        "learning_rate": args.learning_rate,
        "rl": {
            "num_generations": args.generations if args.method == "grpo" else 2,
            "num_iterations": 1,
            "grpo_beta": kl,
            "use_agentic_rollout": False,
            "loss_algo": "grpo",
        },
    }


def eligible_rows(args, tokenizer, destination: Path) -> tuple[int, int]:
    import pyarrow.parquet as parquet

    source = parquet.read_table(args.data / "train.parquet")
    if args.method == "opsd":
        from universetuner.qft.opsd import privileged_question

    keep = []
    for row in source.to_pylist():
        questions = [row["question"]]
        if args.method == "opsd":
            questions.append(privileged_question(row["question"], row["expert"]))
        keep.append(all(
            len(tokenizer.encode(data.format_prompt(tokenizer, question), add_special_tokens=False))
            <= args.max_prompt for question in questions
        ))
    retained = source.filter(keep)
    if retained.num_rows < args.steps * args.batch_size:
        raise ValueError(
            f"{retained.num_rows} eligible training problems cannot fill "
            f"{args.steps} batches of {args.batch_size}; increase --max-prompt or reduce --steps"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    parquet.write_table(retained, temporary, compression="zstd")
    temporary.replace(destination)
    return retained.num_rows, source.num_rows


def run_training(args) -> None:
    if args.dry_run:
        if args.chips is None:
            raise ValueError("--dry-run requires --chips")
        config = make_config(args, args.chips, args.data / "train.parquet")
        print(yaml.safe_dump(config, sort_keys=False))
        return

    from absl import logging
    import jax
    import optax
    import pathwaysutils
    from maxtext.trainers.post_train.rl import train_rl
    from maxtext.utils import model_creation_utils, maxtext_utils
    from transformers import AutoTokenizer
    from tunix.rl.rollout.base_rollout import RolloutConfig
    from tunix.sft.checkpoint_manager import CheckpointManager
    from tunix.sft.metrics_logger import MetricsLogger

    if not hasattr(RolloutConfig, "rollout_vllm_logprobs_mode"):
        raise ValueError("The MaxText rollout adapter needs the Tunix runtime in finetune/README.md")

    if args.pathways:
        pathwaysutils.initialize()
    chips = len(jax.devices())
    platforms = {"tpu", "proxy"} if args.pathways else {"tpu"}
    if jax.process_count() != 1 or jax.devices()[0].platform not in platforms:
        raise RuntimeError("Run from one JAX controller with the requested TPU chips visible")
    if args.chips is not None and chips != args.chips:
        raise ValueError(f"Requested {args.chips} TPU chips, found {chips}")
    if chips == 1:
        os.environ.setdefault("SKIP_JAX_PRECOMPILE", "1")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    target = args.output / args.name
    train_file = target / "eligible-train.parquet"
    config = make_config(args, chips, train_file)
    cfg_path = target / "train.yml"
    if args.method == "grpo":
        from universetuner.qft.reward import preflight

        os.environ["QFT_VERIFIER"] = str(args.verifier)
        preflight()
    else:
        from universetuner.qft.opsd import learner_factory

        train_rl.GrpoLearner = learner_factory(train_rl.GrpoLearner, tokenizer, args.objective)

    target.mkdir(parents=True)
    kept, total = eligible_rows(args, tokenizer, train_file)
    print(f"Using {kept}/{total} training problems within the prompt budget", flush=True)
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))

    if config["rl"]["grpo_beta"] == 0.0:
        def create_actor(trainer, sampler, trainer_devices, sampler_devices, tokenizer_pad_id=None):
            actor, actor_mesh = model_creation_utils.from_pretrained(
                trainer, devices=trainer_devices, wrap_with_tunix_adapter=True,
                tokenizer_pad_id=tokenizer_pad_id,
            )
            rollout_devices = maxtext_utils.create_device_mesh(sampler, sampler_devices)
            rollout_mesh = jax.sharding.Mesh(rollout_devices, sampler.mesh_axes)
            return None, actor_mesh, actor, actor_mesh, rollout_mesh

        model_creation_utils.create_models_and_meshes = create_actor

    if args.optimizer == "sgd" or (args.optimizer == "auto" and chips == 1):
        train_rl.utils_rl.get_optimizer = lambda cfg: optax.chain(
            optax.clip_by_global_norm(1.0), optax.sgd(cfg.learning_rate),
        )
    from universetuner.qft.rollout import install_qwen_sync

    install_qwen_sync()
    logging.set_verbosity(logging.INFO)
    cloud = None if args.local_only else f"{config['base_output_directory']}/{args.name}"
    inputs = args.data.parent.parent / "qft-inputs.json"
    archive = RunArchive(target, cloud, {
        "arguments": vars(args), "chips": [device.device_kind for device in jax.devices()],
        "eligible_training_rows": kept, "total_training_rows": total,
        "staged_inputs": json.loads(inputs.read_text()) if inputs.is_file() else None,
    })
    metrics = ExperimentMetrics(archive, policy_objective=True)
    cluster_base = train_rl.rl_cluster_lib.RLCluster
    original_log = MetricsLogger.log
    original_save = CheckpointManager.save

    class RecordedCluster(cluster_base):
        def __init__(self, *cluster_args, cluster_config, **kwargs):
            cluster_config = replace(
                cluster_config, rollout_config=replace(
                    cluster_config.rollout_config,
                    return_logprobs=True, rollout_vllm_logprobs_mode="raw_logprobs",
                ),
            )
            super().__init__(*cluster_args, cluster_config=cluster_config, **kwargs)

        def generate(self, *generate_args, mode=train_rl.rl_cluster_lib.Mode.TRAIN, **kwargs):
            output = super().generate(*generate_args, mode=mode, **kwargs)
            metrics.log_rollout(output, mode, self.global_steps)
            return replace(output, logprobs=None)

    def log_scalar(logger, prefix, name, value, mode, step):
        metrics.log(prefix, name, value, mode, step)
        return original_log(logger, prefix, name, value, mode, step)

    def save_checkpoint(manager, step, *save_args, **kwargs):
        if int(step) % args.save_every == 0 or int(step) == args.steps:
            archive.publish()
        return original_save(manager, step, *save_args, **kwargs)

    create_components = train_rl.create_rl_components

    def record_config(trainer_config, *component_args, **kwargs):
        trainer_config.tensorboard_dir = str(target / "tensorboard")
        archive.upload(archive.write_json("resolved-config.json", trainer_config.model_dump(
            mode="json", exclude={"hf_access_token"},
        )))
        return create_components(trainer_config, *component_args, **kwargs)

    with (
        archive.record(),
        patch.object(train_rl.rl_cluster_lib, "RLCluster", RecordedCluster),
        patch.object(MetricsLogger, "log", log_scalar),
        patch.object(CheckpointManager, "save", save_checkpoint),
        patch.object(train_rl, "create_rl_components", record_config),
    ):
        train_rl.main(["qft", str(cfg_path)])
