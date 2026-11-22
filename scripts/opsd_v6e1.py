#!/usr/bin/env python3
"""Single-chip (32 GB v6e-1) long-sequence LoRA OPSD trainer, evaluator & benchmark.

Implements three-stage single-base-weight OPSD on Qwen3.5-4B with full GCS archiving:
  1. Student rollout (LoRA ON via vLLM) + QFT verifier reward + rollout archival
     -> release_vllm_for_training() frees KV cache + unrolled vLLM weights (~8.3 GB)
  2. Teacher scoring (LoRA OFF [fixed] / EMA LoRA [ema] / LoRA ON [dynamic], stop_gradient)
     using Splash Attention + completion-only tiled output head -> Top-K / sampled targets
  3. Student training (LoRA ON, AdamW, micro_batch=1 + grad_accum)
     using Splash Attention + full remat (GDN + Qwen3.5 block) + tiled Top-K JSD / Forward KL / Sampled loss
  4. Orbax checkpointing (adapters, ema_adapters, optimizer, step) + metrics/CSV/TensorBoard/rollouts to GCS
  5. Safe LoRA merge -> vLLM weight sync -> drop temp merged weights -> rebuild KV cache
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import gzip
import json
import math
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import yaml

LEAKAGE_RE = re.compile(
    r"reference solution|provided solution|given solution|internal_notes|"
    r"background scratchwork|problem description and a reference",
    re.I,
)


def anti_leakage_teacher_prompt(question: str, reference: str) -> str:
    """Place reference notes first with strict anti-leakage rules and end with the exact question."""
    return (
        "You are solving a physics problem. Below are hidden internal notes containing a verified "
        "derivation and implementation for your private understanding ONLY.\n"
        "CRITICAL RULES:\n"
        "1. Derive the solution completely from scratch in your own words.\n"
        "2. NEVER mention, quote, acknowledge, or allude to any 'reference solution', 'provided solution', "
        "'internal notes', or 'given answer' — write exactly as if only the problem statement were given.\n\n"
        f"<internal_notes>\n{reference}\n</internal_notes>\n\n"
        "Now solve the following problem completely independently:\n\n"
        f"{question}"
    )


def bucket_width(length: int, max_width: int, align: int = 512) -> int:
    """Round up to a compact bucket (power-of-2 up to 4096, then 4096-step) to avoid recompiles."""
    if length <= 0:
        return align
    if length <= 4096:
        w = max(align, 1 << (length - 1).bit_length())
    else:
        w = math.ceil(length / 4096) * 4096
    w = math.ceil(w / align) * align
    return min(w, max_width)


def hbm_stats_gb(device) -> tuple[float, float, float]:
    stats = device.memory_stats() or {}
    cur = stats.get("bytes_in_use", 0) / (1024**3)
    peak = stats.get("peak_bytes_in_use", 0) / (1024**3)
    lim = stats.get("bytes_limit", 0) / (1024**3)
    return cur, peak, lim


def hbm_summary(device) -> str:
    cur, peak, lim = hbm_stats_gb(device)
    return f"HBM cur={cur:.2f}GB peak={peak:.2f}GB / {lim:.2f}GB"


def resolve_resume_checkpoint(path: str):
    """Accept a finalized step dir or find the newest committed step in a run prefix."""
    from etils import epath

    directory = epath.Path(path)
    if directory.name.isdigit() and ((directory / "_METADATA").is_file() or (directory / "commit_success.txt").is_file()):
        return directory
    if directory.name != "checkpoints":
        directory = directory / "checkpoints"
    if directory.is_dir():
        marker = "commit_success.txt" if str(directory).startswith("gs://") else "_METADATA"
        steps = [p for p in directory.iterdir() if p.name.isdigit() and (p / marker).is_file()]
        if steps:
            return max(steps, key=lambda p: int(p.name))
    raise ValueError(f"No finalized OPSD checkpoint at {path}")


def make_argparser() -> argparse.ArgumentParser:
    data_root = Path(os.environ.get("QFT_DATA_ROOT", "/mnt/data")).expanduser().resolve()
    base_model = data_root / "local_llm_model/Qwen3.5-4B-Base"
    work = base_model.with_name(f"{base_model.name}_checkpoints")
    dataset = data_root / "datasets/verify_qft"
    prepared = data_root / "datasets/verify_qft_prepared"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True, help="Run name (used for local dir and GCS archive prefix)")
    p.add_argument("--model", type=Path, default=base_model)
    p.add_argument("--maxtext", type=Path, default=work / "maxtext")
    p.add_argument(
        "--checkpoint",
        default=os.environ.get(
            "QFT_BASE_CHECKPOINT",
            "gs://tpu_2026_local_llm/models/Qwen3.5-4B-Base-maxtext/0/items",
        ),
    )
    p.add_argument("--data", type=Path, default=prepared)
    p.add_argument("--verifier", type=Path, default=dataset / "reward.py")
    p.add_argument("--output", type=Path, default=work / "opsd_runs")
    p.add_argument(
        "--archive",
        default=os.environ.get("QFT_ARCHIVE", "gs://tpu_2026_local_llm/finetune_detail/qft"),
        help="GCS parent prefix for archiving checkpoints, rollouts, and metrics",
    )
    p.add_argument("--local-only", action="store_true", help="Do not upload artifacts to GCS")
    p.add_argument("--resume-from", default="", help="GCS run prefix or finalized checkpoint step to resume from")

    p.add_argument("--difficulty", choices=("easy", "medium", "hard", "all"), default="easy")
    p.add_argument("--steps", type=int, default=30, help="Target total optimizer steps")
    p.add_argument("--batch-size", type=int, default=8, help="Prompts per optimizer step")
    p.add_argument("--generations", type=int, default=1, help="Rollouts per prompt")
    p.add_argument("--rollout-concurrency", type=int, default=8)
    p.add_argument("--rollout-hbm", type=float, default=0.88)

    p.add_argument("--max-prompt", type=int, default=1536, help="Student prompt max tokens (multiple of 64)")
    p.add_argument("--max-teacher-prompt", type=int, default=6144, help="Teacher privileged prompt max tokens")
    p.add_argument("--max-completion", type=int, default=16384, help="Max student rollout completion tokens")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--distill-temperature", type=float, default=1.0)

    p.add_argument("--teacher-mode", choices=("fixed", "dynamic", "ema"), default="fixed")
    p.add_argument("--ema-decay", type=float, default=0.98)
    p.add_argument(
        "--teacher-prompt",
        choices=("anti_leak", "legacy"),
        default="anti_leak",
        help="anti_leak: hidden internal_notes + strict no-reference rules ending with exact question; legacy: original privileged_question",
    )
    p.add_argument(
        "--distill-filter",
        choices=("all", "wrong_only"),
        default="wrong_only",
        help="all: distill every trajectory; wrong_only: only distill reward==0 trajectories (protect correct ones)",
    )
    p.add_argument(
        "--objective",
        choices=("student_topk_rkl", "topk_jsd", "topk_fkl", "sampled"),
        default="student_topk_rkl",
        help="student_topk_rkl: dense Reverse KL on Student Top-K (immune to Teacher meta-token injection)",
    )
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--jsd-beta", type=float, default=0.5, help="Weight on teacher KL in JSD (0.5=symmetric JSD)")
    p.add_argument("--tile-size", type=int, default=256, help="Output head tiling chunk size")

    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--save-every", type=int, default=5, help="Save Orbax checkpoint every N steps")
    p.add_argument("--no-checkpoints", action="store_true", help="Disable Orbax checkpoint saving")
    p.add_argument("--eval-every", type=int, default=10, help="Run validation eval every N steps (0 disables)")
    p.add_argument("--eval-at-start", action="store_true", help="Run Step-0 baseline validation before training")
    p.add_argument("--val-subset", type=int, default=32, help="Number of validation problems to evaluate (0 = all)")
    p.add_argument("--skip-reward", action="store_true", help="Skip sandboxed QFT reward verification")
    p.add_argument("--hours", type=float, default=None, help="Optional soft wall-clock time budget in hours")

    p.add_argument("--stress-comp-len", type=int, default=0)
    p.add_argument("--stress-only", action="store_true")
    return p


def load_opsd_split(
    data_dir: Path,
    split: str,
    tokenizer,
    *,
    difficulty: str,
    max_prompt: int,
    max_teacher_prompt: int,
    teacher_prompt_style: str = "anti_leak",
):
    from universetuner.qft.data import format_prompt
    from universetuner.qft.opsd import privileged_question

    prompt_fn = anti_leakage_teacher_prompt if teacher_prompt_style == "anti_leak" else privileged_question
    rows = []
    skipped = 0
    for row in pq.read_table(data_dir / f"{split}.parquet").to_pylist():
        if difficulty != "all" and not row["key"].startswith(f"{difficulty}/"):
            continue
        s_ids = tokenizer.encode(format_prompt(tokenizer, row["question"]), add_special_tokens=False)
        t_text = format_prompt(tokenizer, prompt_fn(row["question"], row["expert"]))
        t_ids = tokenizer.encode(t_text, add_special_tokens=False)
        if len(s_ids) > max_prompt or len(t_ids) > max_teacher_prompt:
            skipped += 1
            continue
        rows.append({
            "key": row["key"],
            "question": row["question"],
            "verifier": row["verifier"],
            "student_ids": s_ids,
            "teacher_ids": t_ids,
        })
    if not rows:
        raise ValueError(
            f"No eligible {split} rows (skipped={skipped}); increase --max-prompt ({max_prompt}) "
            f"or --max-teacher-prompt ({max_teacher_prompt})"
        )
    return rows, skipped


def install_32gb_memory_patches(stack: ExitStack):
    """Apply the exact GDN & Qwen3.5 block remat patches from sft.py so 20K-32K fits in 32 GB."""
    import jax
    from flax import nnx
    from maxtext.models import qwen3, qwen3_5

    original_gdn_rule = qwen3.jax_chunk_gated_delta_rule
    original_block_call = qwen3_5.Qwen3_5ScannableBlock.__call__

    def checkpointed_gdn_rule(*gdn_args, **gdn_kwargs):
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

    stack.enter_context(patch.object(qwen3, "jax_chunk_gated_delta_rule", checkpointed_gdn_rule))
    stack.enter_context(patch.object(qwen3_5.Qwen3_5ScannableBlock, "__call__", remat_block_call))


def main():
    args = make_argparser().parse_args()

    import sys
    maxtext_src = args.maxtext / "src"
    if not (maxtext_src / "maxtext/configs/models/qwen3.5-4b-base.yml").is_file():
        raise ValueError(f"Missing MaxText Qwen3.5 profile under {maxtext_src}")
    sys.path.insert(0, str(maxtext_src))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(maxtext_src), os.environ.get("PYTHONPATH", "")])
    for k, v in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "JAX_RANDOM_WEIGHTS": "1",
        "NEW_MODEL_DESIGN": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "TPU_BACKEND_TYPE": "jax",
        "TOKENIZERS_PARALLELISM": "false",
        "SKIP_JAX_PRECOMPILE": "1",
    }.items():
        os.environ.setdefault(k, v)

    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from flax.core.spmd import logical_axis_rules
    from orbax import checkpoint as ocp
    from tensorboardX import SummaryWriter
    from transformers import AutoTokenizer
    from maxtext.configs import types
    from maxtext.integration.vllm import maxtext_vllm_adapter, maxtext_vllm_rollout
    from maxtext.utils import model_creation_utils
    from tunix.rl.rollout.base_rollout import RolloutConfig

    from universetuner.qft.archive import ExperimentMetrics, RunArchive, bucket_path
    from universetuner.qft.data import code_block
    from universetuner.qft.model import MODEL_NAME
    from universetuner.qft.paper_grpo import (
        SFT as SFT_YAML,
        _replicate_scalars,
        _tree_mesh,
        batch_indices,
        init_factors,
        merged,
    )
    from universetuner.qft.rollout import install_qwen_sync

    qft_reward = None
    if not args.skip_reward:
        from universetuner.qft.reward import preflight, qft_reward as _qft_reward

        os.environ["QFT_VERIFIER"] = str(args.verifier)
        preflight()
        qft_reward = _qft_reward

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "tpu":
        raise RuntimeError(f"Expected 1 local TPU device, got {devices}")
    dev = devices[0]
    print(f"[init] Device: {dev} ({dev.device_kind}), {hbm_summary(dev)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train_rows, train_skipped = load_opsd_split(
        args.data, "train", tokenizer,
        difficulty=args.difficulty, max_prompt=args.max_prompt, max_teacher_prompt=args.max_teacher_prompt,
        teacher_prompt_style=args.teacher_prompt,
    )
    val_rows, val_skipped = load_opsd_split(
        args.data, "validation", tokenizer,
        difficulty=args.difficulty, max_prompt=args.max_prompt, max_teacher_prompt=args.max_teacher_prompt,
        teacher_prompt_style=args.teacher_prompt,
    )
    if args.val_subset > 0 and len(val_rows) > args.val_subset:
        val_order = np.random.default_rng(args.seed).permutation(len(val_rows))[: args.val_subset]
        val_rows = [val_rows[int(i)] for i in sorted(val_order)]
    steps_per_epoch = len(train_rows) / args.batch_size
    print(
        f"[data] train={len(train_rows)} (skipped={train_skipped}), val={len(val_rows)} (skipped={val_skipped}) | "
        f"batch_size={args.batch_size} => {steps_per_epoch:.1f} steps/epoch",
        flush=True,
    )

    tile = args.tile_size
    raw_max_comp = max(args.max_completion, args.stress_comp_len)
    max_comp_aligned = bucket_width(raw_max_comp, raw_max_comp + 4096, align=tile)
    max_rollout_width = math.ceil((args.max_prompt + args.max_completion) / 64) * 64
    raw_max_train = max(args.max_teacher_prompt + max_comp_aligned, max_rollout_width)
    max_train_width = bucket_width(raw_max_train, raw_max_train + 4096, align=tile)

    run_dir = args.output / args.name
    if run_dir.exists():
        run_dir = args.output / f"{args.name}-{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    rollout_dir = run_dir / "rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)

    cloud = None
    if not args.local_only and args.archive:
        bucket_path(args.archive.rstrip("/"))
        cloud = f"{args.archive.rstrip('/')}/{args.name}"

    lora_cfg = yaml.safe_load(SFT_YAML.read_text())["lora"]
    scale = float(lora_cfg["lora_alpha"]) / float(lora_cfg["lora_rank"])

    engine = {
        "model_name": MODEL_NAME,
        "model_call_mode": "inference",
        "weight_dtype": "bfloat16",
        "scan_layers": False,
        "param_scan_axis": 0,
        "use_multimodal": False,
        "enable_dp_attention": False,
        "allow_split_physical_axes": True,
        "log_config": False,
    }
    cfg = {
        "base_config": str(args.maxtext / "src/maxtext/configs/post_train/rl.yml"),
        "run_name": args.name,
        "model_name": MODEL_NAME,
        "tokenizer_path": str(args.model),
        "load_parameters_path": str(args.checkpoint),
        "base_output_directory": cloud or str(run_dir),
        "tensorboard_dir": str(run_dir / "tensorboard"),
        "log_config": False,
        "use_pathways": False,
        "chips_per_vm": 1,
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
        "attention": "autoselected",
        "ici_fsdp_parallelism": 1,
        "ici_tensor_parallelism": 1,
        "rollout_tensor_parallelism": 1,
        "rollout_data_parallelism": 1,
        "enable_dp_attention": False,
        "vllm_hf_overrides": {"architectures": ["MaxTextForCausalLM"]},
        "vllm_additional_config": {"maxtext_config": engine},
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "hbm_utilization_vllm": args.rollout_hbm,
        "max_num_seqs": args.rollout_concurrency,
        "max_num_batched_tokens": max(2048, args.max_prompt),
        "max_target_length": max_train_width,
        "max_prefill_predict_length": args.max_prompt,
        "decode_sampling_temperature": args.temperature,
        "decode_sampling_nucleus_p": 1.0,
        "decode_sampling_top_k": 0,
        "batch_size": 1,
        "num_batches": args.steps,
        "num_epoch": 1,
        "num_test_batches": 0,
        "num_vocab_tiling": 1,
        "enable_checkpointing": False,
        "dataset_name": "local",
        "learning_rate": args.learning_rate,
    }
    cfg_path = run_dir / "train.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    archive = RunArchive(
        run_dir,
        cloud,
        {
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "chips": [dev.device_kind],
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "steps_per_epoch": steps_per_epoch,
        },
    )
    metrics = ExperimentMetrics(archive, policy_objective=True)
    ckpt_root = cloud or str(run_dir)

    with ExitStack() as stack:
        stack.enter_context(archive.record())
        install_32gb_memory_patches(stack)
        maxtext_vllm_adapter.register()
        install_qwen_sync()

        archive.upload(archive.write_json("recipe.json", {
            "maxtext": cfg,
            "lora": lora_cfg,
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }))
        archive.upload(archive.write_json("split-keys.json", {
            "train": [r["key"] for r in train_rows],
            "validation": [r["key"] for r in val_rows],
        }))

        trainer, _, dev_list, _ = model_creation_utils.setup_configs_and_devices(
            ["qft", str(cfg_path)], {}, config_class=types.RLConfig
        )
        t0 = time.monotonic()
        actor, mesh = model_creation_utils.from_pretrained(
            trainer, devices=dev_list, wrap_with_tunix_adapter=True, tokenizer_pad_id=tokenizer.pad_token_id
        )
        graph, base, other = nnx.split(actor, nnx.Param, ...)
        factors = init_factors(base, lora_cfg, mesh, args.seed)
        ema_factors = jax.tree.map(lambda x: x.copy(), factors) if args.teacher_mode == "ema" else None
        trainable = sum(x.size for x in jax.tree.leaves(factors))
        frozen = sum(x.size for x in jax.tree.leaves(base))
        archive.upload(archive.write_json("model-stats.json", {
            "trainable": trainable,
            "frozen": frozen,
            "adapters": {k: {n: list(x.shape) for n, x in p.items()} for k, p in factors.items()},
        }))
        print(
            f"[model] Loaded in {time.monotonic() - t0:.1f}s | frozen={frozen/1e9:.2f}B "
            f"trainable(LoRA)={trainable/1e6:.2f}M | {hbm_summary(dev)}",
            flush=True,
        )

        opt = (
            optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.learning_rate, weight_decay=0.0))
            if args.grad_clip > 0
            else optax.adamw(args.learning_rate, weight_decay=0.0)
        )
        opt_state = _replicate_scalars(opt.init(factors), mesh)

        inv_temp = np.float32(1.0 / args.distill_temperature)
        top_k = args.top_k
        beta = np.float32(args.jsd_beta)
        objective_name = args.objective

        def _extract_comp_hidden(model, tokens, comp_start, comp_width: int):
            width = tokens.shape[0]
            positions = jnp.arange(width, dtype=jnp.int32)[None]
            decoder = model.base.decoder
            embedding = model.base.token_embedder
            _, hidden, _ = decoder(
                embedding,
                tokens[None],
                positions,
                decoder_segment_ids=jnp.ones_like(positions),
                deterministic=True,
            )
            hidden = hidden.reshape(width, -1)
            comp_h = jax.lax.dynamic_slice(hidden, (comp_start, 0), (comp_width, hidden.shape[-1]))
            return decoder, embedding, comp_h

        def student_proposal_fn(adapter, weights, other_state, tokens, comp_start, resp_ids):
            """Extract Student's own Top-K token indices (closed-book support, immune to Teacher meta-tokens)."""
            model = nnx.merge(graph, merged(weights, adapter, scale), other_state)
            comp_width = resp_ids.shape[0]
            decoder, embedding, comp_h = _extract_comp_hidden(model, tokens, comp_start, comp_width)
            h_tiles = comp_h.reshape(comp_width // tile, tile, comp_h.shape[-1])

            def topk_idx_tile(h):
                logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32) * inv_temp
                _, idx = jax.lax.top_k(logits, k=top_k)
                return idx.astype(jnp.int32)

            idx_all = jax.lax.map(topk_idx_tile, h_tiles)
            return jax.lax.stop_gradient(idx_all.reshape(comp_width, top_k))

        def teacher_score_on_idx_fn(weights, teacher_adapter, other_state, tokens, comp_start, s_idx):
            """Score Student's Top-K indices under Teacher (exact conditional log-probs on Student's Top-K)."""
            w_eff = merged(weights, teacher_adapter, scale) if teacher_adapter is not None else weights
            model = nnx.merge(graph, w_eff, other_state)
            comp_width = s_idx.shape[0]
            decoder, embedding, comp_h = _extract_comp_hidden(model, tokens, comp_start, comp_width)
            h_tiles = comp_h.reshape(comp_width // tile, tile, comp_h.shape[-1])
            idx_tiles = s_idx.reshape(comp_width // tile, tile, top_k)

            def score_idx_tile(inp):
                h, tidx = inp
                logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32) * inv_temp
                t_top_logits = jnp.take_along_axis(logits, tidx, axis=-1)
                t_lp = jax.nn.log_softmax(t_top_logits, axis=-1)
                return jax.nn.log_softmax(jnp.maximum(t_lp, -20.0), axis=-1)

            logp_all = jax.lax.map(score_idx_tile, (h_tiles, idx_tiles))
            return (
                jax.lax.stop_gradient(s_idx),
                jax.lax.stop_gradient(logp_all.reshape(comp_width, top_k)),
            )

        def teacher_score_fn(weights, teacher_adapter, other_state, tokens, comp_start, resp_ids):
            w_eff = merged(weights, teacher_adapter, scale) if teacher_adapter is not None else weights
            model = nnx.merge(graph, w_eff, other_state)
            comp_width = resp_ids.shape[0]
            decoder, embedding, comp_h = _extract_comp_hidden(model, tokens, comp_start, comp_width)
            h_tiles = comp_h.reshape(comp_width // tile, tile, comp_h.shape[-1])
            if objective_name == "sampled":
                id_tiles = resp_ids.reshape(comp_width // tile, tile)

                def score_tile(inp):
                    h, ids = inp
                    logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32) * inv_temp
                    lse = jax.nn.logsumexp(logits, axis=-1)
                    chosen = jnp.take_along_axis(logits, ids[:, None], axis=-1)[:, 0]
                    return chosen - lse

                out = jax.lax.map(score_tile, (h_tiles, id_tiles)).reshape(comp_width)
                return jax.lax.stop_gradient(out)

            def topk_tile(h):
                logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32) * inv_temp
                lse = jax.nn.logsumexp(logits, axis=-1, keepdims=True)
                vals, idx = jax.lax.top_k(logits, k=top_k)
                logp = (vals - lse).astype(jnp.bfloat16)
                return idx.astype(jnp.int32), logp

            idx_all, logp_all = jax.lax.map(topk_tile, h_tiles)
            return (
                jax.lax.stop_gradient(idx_all.reshape(comp_width, top_k)),
                jax.lax.stop_gradient(logp_all.reshape(comp_width, top_k)),
            )

        def student_loss_fn(adapter, weights, other_state, tokens, comp_start, resp_ids, comp_mask, teacher_target):
            model = nnx.merge(graph, merged(weights, adapter, scale), other_state)
            comp_width = resp_ids.shape[0]
            decoder, embedding, comp_h = _extract_comp_hidden(model, tokens, comp_start, comp_width)
            h_tiles = comp_h.reshape(comp_width // tile, tile, comp_h.shape[-1])
            m_tiles = comp_mask.reshape(comp_width // tile, tile)

            if objective_name == "sampled":
                id_tiles = resp_ids.reshape(comp_width // tile, tile)
                t_tiles = teacher_target.reshape(comp_width // tile, tile)

                @jax.checkpoint
                def loss_tile_sampled(inp):
                    h, ids, t_lp, m = inp
                    logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32) * inv_temp
                    lse = jax.nn.logsumexp(logits, axis=-1)
                    s_lp = jnp.take_along_axis(logits, ids[:, None], axis=-1)[:, 0] - lse
                    adv = jax.lax.stop_gradient(t_lp - s_lp)
                    tok_loss = -adv * s_lp
                    kl_est = s_lp - t_lp
                    return (
                        jnp.where(m, tok_loss, 0.0).sum(),
                        jnp.where(m, kl_est, 0.0).sum(),
                    )

                losses, kls = jax.lax.map(loss_tile_sampled, (h_tiles, id_tiles, t_tiles, m_tiles))
                denom = jnp.maximum(comp_mask.sum(), 1.0)
                return losses.sum() / denom, kls.sum() / denom

            t_idx, t_logp = teacher_target
            t_idx_tiles = t_idx.reshape(comp_width // tile, tile, top_k)
            t_lp_tiles = t_logp.reshape(comp_width // tile, tile, top_k)

            @jax.checkpoint
            def loss_tile_topk(inp):
                h, tidx, tlp_in, m = inp
                logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32) * inv_temp

                if objective_name == "student_topk_rkl":
                    # Exact renormalized Reverse KL D_KL(p_S || p_T) on Student's own Top-K support.
                    # Invariant to Teacher's out-of-support mass (including privileged meta-tokens),
                    # strictly >= 0, zero tail-entropy explosion, and zero meta-token injection.
                    s_top_logits = jnp.take_along_axis(logits, tidx, axis=-1)
                    s_renorm_lp = jax.nn.log_softmax(s_top_logits, axis=-1)
                    s_renorm_p = jnp.exp(s_renorm_lp)
                    t_renorm_lp = tlp_in.astype(jnp.float32)
                    tok_loss = jnp.sum(s_renorm_p * (s_renorm_lp - t_renorm_lp), axis=-1)
                    tok_kl = tok_loss
                else:
                    lse = jax.nn.logsumexp(logits, axis=-1, keepdims=True)
                    s_top_lp = jnp.take_along_axis(logits, tidx, axis=-1) - lse
                    t_top_lp = tlp_in.astype(jnp.float32)
                    t_top_p = jnp.exp(t_top_lp)
                    s_top_p = jnp.exp(s_top_lp)
                    t_tail_p = jnp.clip(1.0 - jnp.sum(t_top_p, axis=-1), 1e-7, 1.0)
                    s_tail_p = jnp.clip(1.0 - jnp.sum(s_top_p, axis=-1), 1e-7, 1.0)
                    t_tail_lp = jnp.log(t_tail_p)
                    s_tail_lp = jnp.log(s_tail_p)
                    if objective_name == "topk_fkl":
                        tok_loss = (
                            jnp.sum(t_top_p * (t_top_lp - s_top_lp), axis=-1)
                            + t_tail_p * (t_tail_lp - s_tail_lp)
                        )
                        tok_kl = tok_loss
                    else:
                        t_all_lp = jnp.concatenate([t_top_lp, t_tail_lp[:, None]], axis=-1)
                        s_all_lp = jnp.concatenate([s_top_lp, s_tail_lp[:, None]], axis=-1)
                        t_all_p = jnp.concatenate([t_top_p, t_tail_p[:, None]], axis=-1)
                        s_all_p = jnp.concatenate([s_top_p, s_tail_p[:, None]], axis=-1)
                        m_lp = jnp.logaddexp(t_all_lp + jnp.log(beta), s_all_lp + jnp.log(1.0 - beta))
                        kl_t = jnp.sum(t_all_p * (t_all_lp - m_lp), axis=-1)
                        kl_s = jnp.sum(s_all_p * (s_all_lp - m_lp), axis=-1)
                        tok_loss = beta * kl_t + (1.0 - beta) * kl_s
                        tok_kl = tok_loss

                return (
                    jnp.where(m, tok_loss, 0.0).sum(),
                    jnp.where(m, tok_kl, 0.0).sum(),
                )

            losses, kls = jax.lax.map(loss_tile_topk, (h_tiles, t_idx_tiles, t_lp_tiles, m_tiles))
            denom = jnp.maximum(comp_mask.sum(), 1.0)
            return losses.sum() / denom, kls.sum() / denom

        student_prop_jit = jax.jit(student_proposal_fn)
        teacher_on_idx_jit = jax.jit(teacher_score_on_idx_fn)
        teacher_jit = jax.jit(teacher_score_fn)
        student_vg_jit = jax.jit(jax.value_and_grad(student_loss_fn, has_aux=True))

        @jax.jit
        def apply_update(f, s, total_g):
            updates, new_s = opt.update(total_g, s, f)
            new_f = optax.apply_updates(f, updates)
            return (
                new_f,
                new_s,
                optax.tree.norm(total_g),
                optax.tree.norm(updates),
                optax.tree.norm(new_f),
            )

        @jax.jit
        def accumulate(total_g, grad, denom):
            return jax.tree.map(lambda a, b: a + b / denom, total_g, grad)

        @jax.jit
        def update_ema(ema_f, cur_f):
            d = np.float32(args.ema_decay)
            return jax.tree.map(lambda e, c: d * e + (1.0 - d) * c, ema_f, cur_f)

        @jax.jit
        def add_adapter(w, a, b):
            return (w + scale * (a @ b).reshape(w.shape)).astype(w.dtype)

        def merge_for_vllm(weights, adapters):
            flat = []
            for path, var in nnx.to_flat_state(weights):
                pair = adapters.get("/".join(path))
                if pair is not None:
                    var = var.replace(value=add_adapter(var[...], pair["a"], pair["b"]))
                flat.append((path, var))
            return nnx.from_flat_state(flat)

        def sync_vllm_after_training(rollout_obj, base_state, adapters):
            """Sync merged LoRA weights into vLLM, drop temp merged buffers, THEN reinit KV cache."""
            sampler = rollout_obj._sampler
            merged_w = merge_for_vllm(base_state, adapters)
            orig_reinit = sampler.reinitialize_cache
            sampler.reinitialize_cache = lambda: None
            try:
                rollout_obj.update_params(merged_w)
            finally:
                sampler.reinitialize_cache = orig_reinit
            del merged_w
            jax.effects_barrier()
            sampler.reinitialize_cache()

        def release_vllm_for_training(rollout_obj, base_state):
            """Free both vLLM KV cache AND unrolled Qwen3.5 decoder weights (protecting base aliases)."""
            from tunix.generate import utils as tunix_gen_utils

            rollout_obj.release_for_training(free_weights=False)
            jax.effects_barrier()
            sampler = rollout_obj._sampler
            tgt_flat = tunix_gen_utils._flatten_state(sampler.transformer_state)
            src_flat = tunix_gen_utils._flatten_state(base_state)
            spec_flat = {k: v for k, v in tgt_flat.items() if "rng" not in k}
            tunix_gen_utils._delete_target_buffers(spec_flat, src_flat)
            sampler._model_runner.state_leaves = ()
            jax.effects_barrier()

        def run_one_sequence_opsd(student_ids, teacher_ids, response_ids, cur_factors, cur_ema):
            resp_len = len(response_ids)
            comp_width = bucket_width(resp_len, max_comp_aligned, align=tile)
            s_start = len(student_ids) - 1
            t_start = len(teacher_ids) - 1
            width_s = bucket_width(len(student_ids) + comp_width, max_train_width, align=tile)
            width_t = bucket_width(len(teacher_ids) + comp_width, max_train_width, align=tile)

            s_tokens = np.zeros(width_s, dtype=np.int32)
            s_tokens[: len(student_ids)] = student_ids
            s_tokens[len(student_ids) : len(student_ids) + resp_len] = response_ids

            t_tokens = np.zeros(width_t, dtype=np.int32)
            t_tokens[: len(teacher_ids)] = teacher_ids
            t_tokens[len(teacher_ids) : len(teacher_ids) + resp_len] = response_ids

            resp_padded = np.zeros(comp_width, dtype=np.int32)
            resp_padded[:resp_len] = response_ids
            comp_mask = np.zeros(comp_width, dtype=bool)
            comp_mask[:resp_len] = True

            t_adapter = None if args.teacher_mode == "fixed" else (cur_ema if args.teacher_mode == "ema" else cur_factors)

            t_t0 = time.monotonic()
            if objective_name == "student_topk_rkl":
                s_idx = student_prop_jit(cur_factors, base, other, s_tokens, np.int32(s_start), resp_padded)
                target = teacher_on_idx_jit(base, t_adapter, other, t_tokens, np.int32(t_start), s_idx)
            else:
                target = teacher_jit(base, t_adapter, other, t_tokens, np.int32(t_start), resp_padded)
            jax.block_until_ready(target)
            t_sec = time.monotonic() - t_t0

            s_t0 = time.monotonic()
            (loss, kl_val), grad = student_vg_jit(
                cur_factors, base, other, s_tokens, np.int32(s_start), resp_padded, comp_mask, target
            )
            jax.block_until_ready(grad)
            s_sec = time.monotonic() - s_t0
            return float(loss), float(kl_val), grad, t_sec, s_sec, width_t, width_s, comp_width

        sampling = RolloutConfig(
            max_prompt_length=args.max_prompt,
            max_tokens_to_generate=args.max_completion,
            temperature=args.temperature,
            top_k=-1,
            top_p=1.0,
            return_logprobs=True,
            rollout_vllm_logprobs_mode="raw_logprobs",
            kv_cache_size=max_rollout_width,
            tensor_parallel_size=1,
            data_parallel_size=1,
            expert_parallel_size=1,
            rollout_vllm_enable_dp_attention=False,
            rollout_vllm_hbm_utilization=args.rollout_hbm,
            rollout_vllm_model_version=str(args.model),
            rollout_vllm_max_num_seqs=args.rollout_concurrency,
            rollout_vllm_max_num_batched_tokens=max(2048, args.max_prompt),
            rollout_vllm_additional_config=cfg["vllm_additional_config"],
            rollout_vllm_kwargs={
                "dtype": "bfloat16",
                "enable_prefix_caching": False,
                "hf_overrides": cfg["vllm_hf_overrides"],
            },
        )
        rollout = None
        if not (args.stress_comp_len > 0 and args.stress_only):
            t_r0 = time.monotonic()
            rollout = maxtext_vllm_rollout.MaxTextVllmRollout(actor, tokenizer, mesh, sampling, trainer)
            print(f"[rollout] Initialized vLLM in {time.monotonic() - t_r0:.1f}s | {hbm_summary(dev)}", flush=True)

        with mesh, logical_axis_rules(trainer.logical_axis_rules):
            if args.stress_comp_len > 0:
                row0 = train_rows[0]
                rng = np.random.default_rng(args.seed)
                fake_resp = rng.integers(100, 50000, size=args.stress_comp_len, dtype=np.int32)
                loss, kl_val, grad, t_sec, s_sec, wt, ws, cw = run_one_sequence_opsd(
                    row0["student_ids"], row0["teacher_ids"], fake_resp, factors, ema_factors
                )
                print(
                    f"[stress] PASS! width_T={wt} width_S={ws} comp_width={cw} | "
                    f"T={t_sec:.2f}s S={s_sec:.2f}s loss={loss:.5f} grad_norm={float(optax.tree.norm(grad)):.5f} | {hbm_summary(dev)}",
                    flush=True,
                )
                del grad
                if args.stress_only:
                    return

            step = 0
            best_val = -1.0
            vllm_needs_sync = False

            def make_snapshot():
                snap = dict(step=step, adapters=factors, optimizer=opt_state, best_val=best_val)
                if ema_factors is not None:
                    snap["ema_adapters"] = ema_factors
                return snap

            with ocp.StandardCheckpointer() as checkpointer, SummaryWriter(str(run_dir / "tensorboard")) as writer:
                def log_scalar(name: str, value: float, split: str, idx: int):
                    metrics.log("opsd", name, float(value), split, idx)
                    writer.add_scalar(f"{split}/{name}", float(value), idx)

                if args.resume_from:
                    source = resolve_resume_checkpoint(args.resume_from)
                    restored = checkpointer.restore(source, make_snapshot())
                    step = int(restored["step"])
                    factors = restored["adapters"]
                    opt_state = _replicate_scalars(restored["optimizer"], _tree_mesh(factors))
                    best_val = float(restored["best_val"])
                    if ema_factors is not None and "ema_adapters" in restored:
                        ema_factors = restored["ema_adapters"]
                    vllm_needs_sync = True
                    print(f"[resume] Restored step={step}, best_val={best_val:.4f} from {source}", flush=True)
                    if step >= args.steps:
                        raise ValueError(f"--steps ({args.steps}) must exceed restored step ({step})")

                def run_rollout_batch(batch_rows, split: str, idx: int):
                    samples = []
                    r_t0 = time.monotonic()
                    for off in range(0, len(batch_rows), args.rollout_concurrency):
                        chunk = batch_rows[off : off + args.rollout_concurrency]
                        res = rollout.generate(None, sampling, prompt_token_ids=[r["student_ids"] for r in chunk])
                        scores = (
                            qft_reward(chunk, res.text, [r["verifier"] for r in chunk])
                            if qft_reward is not None
                            else [0.0] * len(chunk)
                        )
                        for row, toks, txt, rew in zip(chunk, res.tokens, res.text, scores, strict=True):
                            toks_arr = np.asarray(toks, dtype=np.int32)
                            truncated = (
                                len(toks_arr) == args.max_completion
                                and (len(toks_arr) == 0 or int(toks_arr[-1]) != tokenizer.eos_token_id)
                            )
                            ext_fail = not bool(code_block(txt))
                            leaked = bool(LEAKAGE_RE.search(txt))
                            samples.append({
                                "row": row,
                                "tokens": toks_arr,
                                "text": txt,
                                "reward": float(rew),
                                "truncated": bool(truncated),
                                "extraction_failed": bool(ext_fail),
                                "leaked": bool(leaked),
                            })
                    return samples, time.monotonic() - r_t0

                def save_rollout_shard(samples, split: str, idx: int):
                    path = rollout_dir / f"{split}-{idx:05d}.jsonl.gz"
                    with gzip.open(path, "wt") as f:
                        for s in samples:
                            f.write(json.dumps({
                                "key": s["row"]["key"],
                                "step": idx,
                                "resp_len": int(len(s["tokens"])),
                                "reward": s["reward"],
                                "truncated": s["truncated"],
                                "extraction_failed": s["extraction_failed"],
                                "leaked": s.get("leaked", False),
                                "loss": s.get("loss"),
                                "kl": s.get("kl"),
                                "width_T": s.get("width_T"),
                                "width_S": s.get("width_S"),
                                "text": s["text"],
                            }, ensure_ascii=False) + "\n")
                    archive.upload(path)

                def run_validation(idx: int, ckpt_path: str | None):
                    nonlocal best_val
                    val_samples, val_sec = run_rollout_batch(val_rows, "val", idx)
                    save_rollout_shard(val_samples, "val", idx)
                    rewards = np.array([s["reward"] for s in val_samples], dtype=np.float64)
                    lens = [len(s["tokens"]) for s in val_samples]
                    mean_r = float(rewards.mean())
                    trunc_rate = float(np.mean([s["truncated"] for s in val_samples]))
                    ext_fail_rate = float(np.mean([s["extraction_failed"] for s in val_samples]))
                    leak_rate = float(np.mean([s["leaked"] for s in val_samples]))
                    tok_s = sum(lens) / max(val_sec, 1e-3)
                    for name, val_num in {
                        "reward_mean": mean_r,
                        "mean_resp_len": float(np.mean(lens)),
                        "truncation_rate": trunc_rate,
                        "extraction_fail_rate": ext_fail_rate,
                        "leakage_rate": leak_rate,
                        "eval_seconds": val_sec,
                        "eval_tok_per_sec": tok_s,
                    }.items():
                        log_scalar(name, val_num, "validation", idx)
                    archive.upload(archive.write_json(f"validation-{idx:05d}.json", {
                        "step": idx,
                        "num_problems": len(val_samples),
                        "reward_mean": mean_r,
                        "mean_resp_len": float(np.mean(lens)),
                        "truncation_rate": trunc_rate,
                        "extraction_fail_rate": ext_fail_rate,
                        "leakage_rate": leak_rate,
                        "eval_seconds": val_sec,
                        "eval_tok_per_sec": tok_s,
                        "per_problem": {s["row"]["key"]: s["reward"] for s in val_samples},
                    }))
                    if mean_r > best_val:
                        best_val = mean_r
                        archive.upload(archive.write_json("best.json", {
                            "step": idx,
                            "reward_mean": best_val,
                            "checkpoint": ckpt_path,
                        }))
                    writer.flush()
                    archive.publish()
                    print(
                        f"[val step {idx}] reward={mean_r:.4f} (best={best_val:.4f}) | "
                        f"mean_len={np.mean(lens):.0f} trunc={trunc_rate:.1%} ext_fail={ext_fail_rate:.1%} leak={leak_rate:.1%} | "
                        f"{val_sec:.1f}s ({tok_s:.1f} tok/s)",
                        flush=True,
                    )

                if vllm_needs_sync:
                    release_vllm_for_training(rollout, base)
                    sync_vllm_after_training(rollout, base, factors)
                    vllm_needs_sync = False

                if args.eval_at_start and step == 0 and args.eval_every > 0:
                    run_validation(0, None)

                deadline = (
                    time.time() + args.hours * 3600 - 300
                    if args.hours is not None
                    else float(os.environ.get("QFT_DEADLINE_EPOCH", "inf"))
                )
                step_history = []
                completed_step = step
                last_saved_step = step if args.resume_from else -1

                def save_emergency_checkpoint():
                    if args.no_checkpoints or completed_step <= 0 or completed_step == last_saved_step:
                        return
                    emergency_path = f"{ckpt_root}/checkpoints/{completed_step}"
                    try:
                        snap = dict(step=completed_step, adapters=factors, optimizer=opt_state, best_val=best_val)
                        if ema_factors is not None:
                            snap["ema_adapters"] = ema_factors
                        checkpointer.save(emergency_path, snap)
                        checkpointer.wait_until_finished()
                        writer.flush()
                        archive.publish()
                        print(f"[emergency] Saved last completed step={completed_step} -> {emergency_path}", flush=True)
                    except Exception as save_exc:
                        print(f"[emergency] Failed to save checkpoint at step={completed_step}: {save_exc}", flush=True)

                try:
                    while step < args.steps:
                        step_t0 = time.monotonic()
                        step += 1

                        # Stage 1: Sync updated LoRA weights (for step > 1) and generate Student rollouts
                        sync_sec = 0.0
                        if vllm_needs_sync:
                            s0 = time.monotonic()
                            sync_vllm_after_training(rollout, base, factors)
                            sync_sec = time.monotonic() - s0
                            vllm_needs_sync = False
                            print(f"[step {step}] Synced LoRA & restored vLLM in {sync_sec:.1f}s | {hbm_summary(dev)}", flush=True)

                        rows_batch = [train_rows[i] for i in batch_indices(step, args.batch_size, len(train_rows), args.seed)]
                        requested = [r for r in rows_batch for _ in range(args.generations)]
                        samples, rollout_sec = run_rollout_batch(requested, "train", step)

                        gen_lens = [len(s["tokens"]) for s in samples]
                        total_gen_toks = sum(gen_lens)
                        rollout_tok_s = total_gen_toks / max(rollout_sec, 1e-3)
                        train_reward = float(np.mean([s["reward"] for s in samples]))
                        train_trunc = float(np.mean([s["truncated"] for s in samples]))
                        train_ext_fail = float(np.mean([s["extraction_failed"] for s in samples]))
                        train_leak = float(np.mean([s["leaked"] for s in samples]))
                        print(
                            f"[step {step}/{args.steps}] Rollout {rollout_sec:.1f}s | n={len(samples)} "
                            f"reward={train_reward:.3f} leak={train_leak:.1%} mean_len={np.mean(gen_lens):.0f} max_len={max(gen_lens)} "
                            f"({rollout_tok_s:.1f} tok/s) | {hbm_summary(dev)}",
                            flush=True,
                        )

                        # Free vLLM KV cache + unrolled decoder weights before Teacher/Student
                        release_vllm_for_training(rollout, base)
                        vllm_needs_sync = True

                        # Stage 2 & 3: Teacher Scoring + Student LoRA Backward (micro_batch=1, grad_accum)
                        total_grad = jax.tree.map(jnp.zeros_like, factors)
                        if args.distill_filter == "wrong_only":
                            valid_samples = [s for s in samples if len(s["tokens"]) > 0 and s["reward"] < 0.5]
                        else:
                            valid_samples = [s for s in samples if len(s["tokens"]) > 0]
                        denom = np.float32(max(1, len(valid_samples)))
                        loss_sum = kl_sum = t_total = s_total = 0.0
                        for idx_s, s in enumerate(valid_samples):
                            loss, kl_val, grad, t_sec, s_sec, wt, ws, cw = run_one_sequence_opsd(
                                s["row"]["student_ids"], s["row"]["teacher_ids"], s["tokens"], factors, ema_factors
                            )
                            s["loss"] = loss
                            s["kl"] = kl_val
                            s["width_T"] = wt
                            s["width_S"] = ws
                            total_grad = accumulate(total_grad, grad, denom)
                            loss_sum += loss
                            kl_sum += kl_val
                            t_total += t_sec
                            s_total += s_sec

                        if valid_samples:
                            new_factors, new_opt_state, g_norm, u_norm, a_norm = apply_update(factors, opt_state, total_grad)
                            g_norm_f, u_norm_f, a_norm_f = float(g_norm), float(u_norm), float(a_norm)
                            mean_loss = loss_sum / len(valid_samples)
                            mean_kl = kl_sum / len(valid_samples)
                            if not (math.isfinite(g_norm_f) and math.isfinite(mean_loss)):
                                raise FloatingPointError(f"Non-finite OPSD update at step {step}: loss={mean_loss}, grad={g_norm_f}")
                            factors, opt_state = new_factors, new_opt_state
                            if ema_factors is not None:
                                ema_factors = update_ema(ema_factors, factors)
                        else:
                            g_norm_f = u_norm_f = mean_loss = mean_kl = 0.0
                            a_norm_f = float(optax.tree.norm(factors))
                        completed_step = step

                        save_rollout_shard(samples, "train", step)

                        step_sec = time.monotonic() - step_t0
                        hbm_cur, hbm_peak, _ = hbm_stats_gb(dev)
                        step_history.append({
                            "step": step,
                            "step_sec": step_sec,
                            "rollout_sec": rollout_sec,
                            "teacher_sec": t_total,
                            "student_sec": s_total,
                            "sync_sec": sync_sec,
                            "gen_tokens": total_gen_toks,
                            "rollout_tok_per_sec": rollout_tok_s,
                        })
                        # Compute steady-state speed estimate (drop first 2 warmup/compile steps if available)
                        steady = step_history[2:] if len(step_history) > 2 else step_history
                        avg_step_sec = float(np.mean([h["step_sec"] for h in steady]))
                        avg_rollout_sec = float(np.mean([h["rollout_sec"] for h in steady]))
                        avg_train_sec = float(np.mean([h["teacher_sec"] + h["student_sec"] for h in steady]))
                        avg_tok_s = float(np.mean([h["rollout_tok_per_sec"] for h in steady]))
                        eta_1epoch_hr = (avg_step_sec * steps_per_epoch) / 3600.0
                        eta_3epoch_hr = eta_1epoch_hr * 3.0
                        eta_remaining_min = (avg_step_sec * (args.steps - step)) / 60.0

                        for name, val_num in {
                            "loss": mean_loss,
                            "kl": mean_kl,
                            "reward_mean": train_reward,
                            "truncation_rate": train_trunc,
                            "extraction_fail_rate": train_ext_fail,
                            "leakage_rate": train_leak,
                            "mean_resp_len": float(np.mean(gen_lens)),
                            "max_resp_len": float(max(gen_lens)),
                            "generated_tokens": float(total_gen_toks),
                            "grad_norm": g_norm_f,
                            "update_norm": u_norm_f,
                            "adapter_norm": a_norm_f,
                            "rollout_seconds": rollout_sec,
                            "rollout_tok_per_sec": rollout_tok_s,
                            "teacher_seconds": t_total,
                            "student_seconds": s_total,
                            "sync_seconds": sync_sec,
                            "step_seconds": step_sec,
                            "hbm_cur_gb": hbm_cur,
                            "hbm_peak_gb": hbm_peak,
                            "distilled_count": float(len(valid_samples)),
                            "eta_1epoch_hours": eta_1epoch_hr,
                        }.items():
                            log_scalar(name, val_num, "train", step)

                        timed = time.time() + avg_step_sec >= deadline
                        do_eval = args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps)
                        do_save = not args.no_checkpoints and (
                            step == 1 or step % args.save_every == 0 or step == args.steps or do_eval or timed
                        )
                        ckpt_path = f"{ckpt_root}/checkpoints/{step}" if do_save else None
                        if do_save:
                            checkpointer.save(ckpt_path, make_snapshot())
                            checkpointer.wait_until_finished()
                            last_saved_step = step
                            print(f"[step {step}] Saved checkpoint -> {ckpt_path}", flush=True)

                        speed_report = {
                            "step": step,
                            "target_steps": args.steps,
                            "steady_sample_count": len(steady),
                            "avg_step_seconds": avg_step_sec,
                            "avg_rollout_seconds": avg_rollout_sec,
                            "avg_teacher_student_seconds": avg_train_sec,
                            "avg_rollout_tok_per_sec": avg_tok_s,
                            "steps_per_epoch": steps_per_epoch,
                            "estimated_1_epoch_hours": eta_1epoch_hr,
                            "estimated_3_epochs_hours": eta_3epoch_hr,
                            "estimated_100_steps_hours": (avg_step_sec * 100.0) / 3600.0,
                            "estimated_remaining_minutes": eta_remaining_min,
                            "estimated_cost_1_epoch_usd_spot": eta_1epoch_hr * 1.35,
                            "hbm_peak_gb": hbm_peak,
                        }
                        archive.upload(archive.write_json("speed_benchmark.json", speed_report))
                        archive.upload(archive.write_json("progress.json", {
                            "step": step,
                            "target": args.steps,
                            "loss": mean_loss,
                            "kl": mean_kl,
                            "train_reward": train_reward,
                            "best_val_reward": best_val,
                            "checkpoint": ckpt_path,
                            "step_seconds": step_sec,
                            "eta_remaining_minutes": eta_remaining_min,
                        }))
                        writer.flush()
                        archive.publish()

                        print(
                            f"[step {step}/{args.steps}] DONE {step_sec:.1f}s (roll={rollout_sec:.1f}s T={t_total:.1f}s S={s_total:.1f}s) | "
                            f"loss={mean_loss:.5f} kl={mean_kl:.5f} reward={train_reward:.3f} grad={g_norm_f:.4f} | "
                            f"ETA_rem={eta_remaining_min:.1f}m | 1-epoch≈{eta_1epoch_hr:.2f}h (~${eta_1epoch_hr*1.35:.2f}) | {hbm_summary(dev)}",
                            flush=True,
                        )

                        if do_eval and not timed:
                            s0 = time.monotonic()
                            sync_vllm_after_training(rollout, base, factors)
                            vllm_needs_sync = False
                            print(f"[val step {step}] Synced LoRA in {time.monotonic() - s0:.1f}s", flush=True)
                            run_validation(step, ckpt_path)

                        if timed and step < args.steps:
                            archive.final_state = "time_limit"
                            print(f"[stop] Reached soft time limit at step {step}/{args.steps}", flush=True)
                            break


                except BaseException:
                    save_emergency_checkpoint()
                    raise

if __name__ == "__main__":
    main()
