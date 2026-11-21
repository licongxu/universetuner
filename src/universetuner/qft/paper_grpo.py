"""The Easy GRPO experiment, using the QFT SFT adapter targets on Qwen3.5."""

import json
import logging
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import yaml

from universetuner.qft.archive import ExperimentMetrics, RunArchive
from universetuner.qft.data import code_block, format_prompt
from universetuner.qft.train import make_config

SFT = Path(__file__).resolve().parents[3] / "finetune/configs/qft_sft_easy_qwen3_30b_lora.yml"


def recipe(args):
    from copy import copy

    if (args.chips != 4 or args.tp not in (1, 2, 4) or args.chips % args.tp != 0
            or args.pathways or args.kl != 0 or args.optimizer != "adamw"
            or args.eval_every < 0 or args.batch_size > 1026 or args.seed < 0
            or getattr(args, "ppo_epochs", 1) < 1 or getattr(args, "mini_batches", 1) < 1
            or getattr(args, "grad_clip", 0.0) < 0
            or (args.hours is not None and (args.hours <= 0 or args.no_checkpoints))):
        raise ValueError("Easy GRPO requires one v6e-4 host, TP in (1, 2, 4), AdamW, KL=0 and valid budgets")
    # The trainer pads the concatenated sequence for GDN. Sampling retains the
    # exact (potentially unaligned) response limit specified by the experiment.
    aligned = copy(args)
    aligned.method = "grpo"
    aligned.max_completion = math.ceil(args.max_completion / 64) * 64
    cfg = make_config(aligned, args.chips, args.data / "train.parquet")
    cfg.update(attention="autoselected", max_target_length=cfg_width(args), max_num_seqs=max(1, math.ceil(args.rollout_concurrency / (args.chips // args.tp))),
               max_num_batched_tokens=max(2048, args.max_prompt))
    lora = yaml.safe_load(SFT.read_text())["lora"]
    return cfg, lora


def easy_rows(args, tokenizer):
    import pyarrow.parquet as pq

    splits = []
    for split, count in [("train", 1026), ("validation", 80)]:
        rows = []
        for row in pq.read_table(args.data / f"{split}.parquet", columns=["key", "question", "verifier"]).to_pylist():
            if row["key"].startswith("easy/"):
                ids = tokenizer.encode(format_prompt(tokenizer, row["question"]), add_special_tokens=False)
                if len(ids) > args.max_prompt:
                    raise ValueError(f"{row['key']} needs {len(ids)} prompt tokens")
                rows.append({**row, "ids": ids})
        if len(rows) != count or len({r["key"] for r in rows}) != count:
            raise ValueError(f"Expected {count} distinct Easy {split} problems")
        splits.append(rows)
    if {r["key"] for r in splits[0]} & {r["key"] for r in splits[1]}:
        raise ValueError("Easy train and validation overlap")
    return splits


def batch_indices(step, batch_size, pool_size, seed):
    # Shuffle without replacement per epoch. Join the tail to the next epoch.
    indices = []
    pos = (step - 1) * batch_size
    while len(indices) < batch_size:
        epoch, offset = divmod(pos, pool_size)
        order = np.random.default_rng([seed, epoch]).permutation(pool_size)
        take = min(batch_size - len(indices), pool_size - offset)
        indices.extend(order[offset:offset + take].tolist())
        pos += take
    return indices


def init_factors(weights, config, mesh, seed):
    import jax
    from flax import nnx
    from jax.sharding import NamedSharding, PartitionSpec

    rank = config["lora_rank"]
    factors = {}
    rng = np.random.default_rng(seed)
    targets = re.compile(config["lora_module_path"])
    for path, variable in nnx.to_flat_state(weights):
        name = "/".join(path)
        if path[-1] != "kernel" or not targets.fullmatch(name.removeprefix("base/").removesuffix("/kernel")):
            continue
        shape = variable[...].shape
        repeats, width, *output = shape
        placement = NamedSharding(mesh, PartitionSpec())
        a = rng.standard_normal((repeats, width, rank), dtype=np.float32) / np.sqrt(np.float32(width))
        b = np.zeros((repeats, rank, math.prod(output)), np.float32)
        factors[name] = {"a": jax.device_put(a, placement), "b": jax.device_put(b, placement)}
    # Three GDN slots x (2 attention + 3 MLP), one full slot x (4 + 3).
    if len(factors) != 22:
        raise ValueError(f"Expected 22 scanned SFT kernels, found {sorted(factors)}")
    return factors


def merged(weights, factors, scale):
    from flax import nnx
    flat = []
    for path, var in nnx.to_flat_state(weights):
        pair = factors.get("/".join(path))
        if pair is not None:
            w = var[...]
            delta = (pair["a"] @ pair["b"]).reshape(w.shape)
            var = var.replace(value=(w + scale * delta).astype(w.dtype))
        flat.append((path, var))
    return nnx.from_flat_state(flat)


def clipped_loss(logp, old, advantage, mask):
    import jax.numpy as jnp

    ratio = jnp.exp(jnp.where(mask, logp - old, 0.0))
    surrogate = jnp.minimum(ratio * advantage, jnp.clip(ratio, 0.8, 1.28) * advantage)
    return -jnp.where(mask, surrogate, 0.).sum() / mask.sum()


def resume_checkpoint(path):
    """Accept a finalized step or find the newest committed step in a run."""
    from etils import epath

    directory = epath.Path(path)
    if directory.name.isdigit() and (directory / "_METADATA").is_file():
        return directory
    if directory.name != "checkpoints":
        directory = directory / "checkpoints"
    if directory.is_dir():
        marker = "commit_success.txt" if str(directory).startswith("gs://") else "_METADATA"
        steps = [p for p in directory.iterdir() if p.name.isdigit() and (p / marker).is_file()]
        if steps:
            return max(steps, key=lambda p: int(p.name))
    raise ValueError(f"No finalized Easy GRPO checkpoint at {path}")


def replay_rollouts(source, rows, repeats, step, args, tokenizer, archive, output):
    """Load and verify archived rollout shards for one optimizer step."""
    import gzip
    import io
    from etils import epath

    directory = epath.Path(source)
    if directory.name != "rollouts" and (directory / "rollouts").is_dir():
        directory = directory / "rollouts"
    if not directory.is_dir():
        raise ValueError(f"No rollout directory at {source}")
    prefix = f"train-{step:05d}-"
    shards = [p for p in directory.iterdir() if p.name.startswith(prefix) and p.name.endswith(".jsonl.gz")]
    if not shards:
        raise ValueError(f"No {prefix}*.jsonl.gz shards found in {directory}")
    shards.sort(key=lambda p: int(p.name.removeprefix(prefix).removesuffix(".jsonl.gz")))

    expected = [row for row in rows for _ in range(repeats)]
    records = []
    copied = []
    for shard in shards:
        raw = shard.read_bytes()
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as file:
            records.extend(json.loads(line) for line in file)
        local_copy = output / shard.name
        local_copy.write_bytes(raw)
        copied.append(local_copy)

    if len(records) != len(expected):
        raise ValueError(f"Expected {len(expected)} archived rollouts for step {step}, found {len(records)}")

    samples = []
    max_width = cfg_width(args)
    for idx, (row, rec) in enumerate(zip(expected, records, strict=True)):
        if rec.get("key") != row["key"]:
            raise ValueError(f"Archived rollout {idx} key {rec.get('key')!r} != expected {row['key']!r}")
        if rec.get("policy_step") != step - 1:
            raise ValueError(f"Archived rollout {idx} policy_step {rec.get('policy_step')!r} != {step - 1}")
        tokens = np.asarray(rec["tokens"], dtype=np.int32)
        old = np.asarray(rec["logprobs"], dtype=np.float32)
        if tokens.ndim != 1 or not len(tokens) or len(tokens) > args.max_completion:
            raise ValueError(f"Archived rollout {idx} has invalid token length {len(tokens)}")
        if old.shape != (len(tokens),) or not np.all(np.isfinite(old)):
            raise ValueError(f"Archived rollout {idx} has invalid logprobs")
        if len(row["ids"]) + len(tokens) > max_width:
            raise ValueError(f"Archived rollout {idx} total length exceeds padded context {max_width}")
        reward = float(rec["reward"])
        if reward not in (0.0, 1.0):
            raise ValueError(f"Archived rollout {idx} has non-binary reward {reward!r}")
        truncated = len(tokens) == args.max_completion and int(tokens[-1]) != tokenizer.eos_token_id
        extraction_failed = not bool(code_block(rec["text"]))
        if bool(rec.get("truncated")) != truncated:
            raise ValueError(f"Archived rollout {idx} truncated flag mismatch")
        if bool(rec.get("extraction_failed")) != extraction_failed:
            raise ValueError(f"Archived rollout {idx} extraction_failed flag mismatch")
        samples.append((row["ids"], tokens, old, reward, truncated, extraction_failed))

    for local_copy in copied:
        archive.upload(local_copy)
        if archive.cloud:
            local_copy.unlink()
    archive.upload(archive.write_json(f"replay-step-{step:05d}.json", {
        "source": str(directory), "step": step, "policy_step": step - 1,
        "shards": [p.name for p in shards], "problem_keys": [r["key"] for r in rows],
        "completions": len(samples), "generated_tokens": sum(len(s[1]) for s in samples),
        "passed": int(sum(s[3] for s in samples)), "truncations": int(sum(s[4] for s in samples)),
        "extraction_failures": int(sum(s[5] for s in samples)),
    }))
    archive.upload(archive.write_json("sampling-progress.json", {
        "split": "train", "step": step, "completed": len(samples), "requested": len(expected),
        "last_group_mean_reward": float(np.mean([s[3] for s in samples[-repeats:]])),
        "last_shard": f"rollouts/{shards[-1].name}", "replayed_from": str(directory),
    }))
    return samples


def run(args):
    cfg, lora = recipe(args)
    spec = {"maxtext": cfg, "lora": lora, "arguments": vars(args),
            "epsilon_low": 0.2, "epsilon_high": 0.28, "entropy_coefficient": 0,
            "lr_schedule": "constant", "weight_decay": 0.0}
    if args.dry_run:
        print(json.dumps(spec, indent=2, default=str))
        return

    import jax
    from transformers import AutoTokenizer
    from universetuner.qft.reward import preflight

    os.environ["QFT_VERIFIER"] = str(args.verifier)
    os.environ.setdefault("SKIP_JAX_PRECOMPILE", "1")
    preflight()
    devices = jax.devices()
    if len(devices) != 4 or jax.process_count() != 1 or any(d.platform != "tpu" for d in devices):
        raise ValueError(f"Expected four local TPU chips, got {devices}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train, val = easy_rows(args, tokenizer)
    local = args.output / args.name
    local.mkdir(parents=True)
    (local / "train.yml").write_text(yaml.safe_dump(cfg))
    cloud = None if args.local_only else args.archive.rstrip("/") + "/" + args.name
    archive = RunArchive(local, cloud, {"arguments": vars(args), "chips": [d.device_kind for d in devices],
                                        "train_rows": len(train), "validation_rows": len(val)})
    from absl import logging as absl_logging
    absl_logging.set_verbosity(logging.INFO)
    with archive.record():
        archive.upload(archive.write_json("recipe.json", spec))
        archive.upload(archive.write_json("split-keys.json", {
            "train": [r["key"] for r in train], "validation": [r["key"] for r in val]}))
        if args.profile_tpu:
            from threading import Event, Thread
            from universetuner.qft.tpu_profile import telemetry

            stop = Event()
            monitor = Thread(target=telemetry, args=(archive, stop), daemon=True)
            monitor.start()
            try:
                execute(args, archive, cfg, lora, tokenizer, train, val)
            finally:
                stop.set()
                monitor.join()
        else:
            execute(args, archive, cfg, lora, tokenizer, train, val)


def _replicate_scalars(tree, mesh):
    import jax

    if mesh is None:
        return tree
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    return jax.tree.map(
        lambda x: jax.device_put(x, replicated) if isinstance(x, jax.Array) and x.ndim == 0 else x,
        tree,
    )


def _tree_mesh(tree):
    import jax

    for leaf in jax.tree.leaves(tree):
        sharding = getattr(leaf, "sharding", None)
        if isinstance(sharding, jax.sharding.NamedSharding):
            return sharding.mesh
    return None


def execute(args, archive, cfg, lora, tokenizer, train, val):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from flax.core.spmd import logical_axis_rules
    from maxtext.configs import types
    from maxtext.integration.vllm import maxtext_vllm_adapter, maxtext_vllm_rollout
    from maxtext.utils import model_creation_utils
    from tunix.rl.rollout.base_rollout import RolloutConfig
    from universetuner.qft.rollout import install_qwen_sync

    maxtext_vllm_adapter.register()
    trainer, _, devices, _ = model_creation_utils.setup_configs_and_devices(
        ["qft", str(archive.local / "train.yml")], {}, config_class=types.RLConfig)
    archive.upload(archive.write_json("resolved-config.json", trainer.model_dump(mode="json", exclude={"hf_access_token"})))
    actor, mesh = model_creation_utils.from_pretrained(
        trainer, devices=devices, wrap_with_tunix_adapter=True, tokenizer_pad_id=tokenizer.pad_token_id)
    graph, base, other = nnx.split(actor, nnx.Param, ...)
    scale = lora["lora_alpha"] / lora["lora_rank"]
    factors = init_factors(base, lora, mesh, args.seed)
    archive.upload(archive.write_json("model-stats.json", {
        "trainable": sum(x.size for x in jax.tree.leaves(factors)),
        "frozen": sum(x.size for x in jax.tree.leaves(base)),
        "adapters": {k: {n: list(x.shape) for n, x in p.items()} for k, p in factors.items()}}))
    grad_clip = getattr(args, "grad_clip", 0.0)
    if grad_clip > 0:
        opt = optax.chain(optax.clip_by_global_norm(grad_clip), optax.adamw(args.learning_rate, weight_decay=0.))
    else:
        opt = optax.adamw(args.learning_rate, weight_decay=0.)
    state = _replicate_scalars(opt.init(factors), mesh)
    install_qwen_sync()
    dp = args.chips // args.tp
    sampling = RolloutConfig(
        max_prompt_length=args.max_prompt, max_tokens_to_generate=args.max_completion,
        temperature=args.temperature, top_k=-1, top_p=1., return_logprobs=True,
        rollout_vllm_logprobs_mode="raw_logprobs", kv_cache_size=cfg["max_target_length"],
        tensor_parallel_size=args.tp, data_parallel_size=dp, expert_parallel_size=1,
        rollout_vllm_enable_dp_attention=(dp > 1),
        rollout_vllm_hbm_utilization=cfg["hbm_utilization_vllm"],
        rollout_vllm_model_version=str(args.model), rollout_vllm_max_num_seqs=max(1, math.ceil(args.rollout_concurrency / dp)),
        rollout_vllm_max_num_batched_tokens=cfg["max_num_batched_tokens"],
        rollout_vllm_additional_config=cfg["vllm_additional_config"],
        rollout_vllm_kwargs={"dtype": "bfloat16", "enable_prefix_caching": False,
                             "hf_overrides": cfg["vllm_hf_overrides"]},
    )
    rollout = maxtext_vllm_rollout.MaxTextVllmRollout(actor, tokenizer, mesh, sampling, trainer)

    def objective(adapter, weights, other_state, tokens, mask, old, advantage, row_weight=None):
        model = nnx.merge(graph, merged(weights, adapter, scale), other_state)
        decoder = model.base.decoder
        embedding = model.base.token_embedder
        if tokens.ndim == 1:
            positions = jnp.arange(tokens.shape[0], dtype=jnp.int32)[None]
            _, hidden, _ = decoder(embedding, tokens[None], positions,
                                   decoder_segment_ids=jnp.ones_like(positions), deterministic=True)
            labels = jnp.roll(tokens, -1)
            tile = min(512, tokens.shape[0])
            @jax.checkpoint
            def token_scores(inputs):
                h, ids = inputs
                logits = decoder.apply_output_head(embedding, h[None], True, "train")[0].astype(jnp.float32)
                chosen = jnp.take_along_axis(logits, ids[:, None], axis=-1)[:, 0]
                return chosen - jax.nn.logsumexp(logits, -1)
            logp = jax.lax.map(token_scores, (hidden.reshape(-1, tile, hidden.shape[-1]),
                                              labels.reshape(-1, tile))).reshape(-1)[:-1]
            ratio = jnp.exp(jnp.where(mask, logp - old, 0.))
            outside_clip = ((ratio < 0.8) | (ratio > 1.28)) & mask
            return clipped_loss(logp, old, advantage, mask), (outside_clip.sum(), jnp.where(mask, logp - old, 0.).sum())
        bsz, width = tokens.shape
        positions = jnp.broadcast_to(jnp.arange(width, dtype=jnp.int32)[None, :], (bsz, width))
        _, hidden, _ = decoder(embedding, tokens, positions,
                               decoder_segment_ids=jnp.ones_like(positions), deterministic=True)
        hidden = hidden.reshape(bsz, width, -1)
        labels = jnp.roll(tokens, -1, axis=1)
        tile = min(512, width)
        num_tiles = width // tile
        h_tiles = jnp.swapaxes(hidden.reshape(bsz, num_tiles, tile, hidden.shape[-1]), 0, 1)
        id_tiles = jnp.swapaxes(labels.reshape(bsz, num_tiles, tile), 0, 1)
        @jax.checkpoint
        def token_scores_batched(inputs):
            h, ids = inputs
            logits = decoder.apply_output_head(embedding, h, True, "train").astype(jnp.float32)
            chosen = jnp.take_along_axis(logits, ids[..., None], axis=-1)[..., 0]
            return chosen - jax.nn.logsumexp(logits, -1)
        logp = jnp.swapaxes(jax.lax.map(token_scores_batched, (h_tiles, id_tiles)), 0, 1).reshape(bsz, width)[:, :-1]
        active_mask = mask & (row_weight[:, None] > 0)
        ratio = jnp.exp(jnp.where(active_mask, logp - old, 0.))
        outside_clip = ((ratio < 0.8) | (ratio > 1.28)) & active_mask
        adv = advantage[:, None]
        surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.28) * adv)
        seq_loss = -jnp.where(mask, surrogate, 0.).sum(axis=1) / jnp.maximum(mask.sum(axis=1), 1)
        total_loss = (seq_loss * row_weight).sum()
        return total_loss, (outside_clip.sum(), jnp.where(active_mask, logp - old, 0.).sum())

    with mesh, logical_axis_rules(trainer.logical_axis_rules):
        training_loop(args, archive, train, val, tokenizer, rollout, sampling, base, other,
                      factors, state, opt, jax.jit(jax.value_and_grad(objective, has_aux=True)), scale)


def training_loop(args, archive, train, val, tokenizer, rollout, sampling, base, other,
                  factors, state, opt, gradient, scale):
    import gzip
    import jax
    import jax.numpy as jnp
    import optax
    from orbax import checkpoint as ocp
    from tensorboardX import SummaryWriter
    from universetuner.qft.reward import qft_reward

    metrics = ExperimentMetrics(archive, policy_objective=True)
    root = archive.cloud or str(archive.local)

    @jax.jit
    def add_adapter(w, a, b):
        return (w + scale * (a @ b).reshape(w.shape)).astype(w.dtype)

    def merge(weights, adapters):
        from flax import nnx

        flat = []
        for path, var in nnx.to_flat_state(weights):
            pair = adapters.get("/".join(path))
            if pair is not None:
                var = var.replace(value=add_adapter(var[...], pair["a"], pair["b"]))
            flat.append((path, var))
        return nnx.from_flat_state(flat)

    step = 0
    best = -1.0
    deadline = float(os.environ.get("QFT_DEADLINE_EPOCH", "inf"))
    if args.hours is not None:
        deadline = min(deadline, time.time() + args.hours * 3600)
    output = archive.local / "rollouts"
    output.mkdir()

    def snapshot():
        return dict(step=step, adapters=factors, optimizer=state, best_mean=best)

    def sync():
        rollout.update_params(merge(base, factors))
        rollout.restore_after_training()

    @jax.jit
    def apply(f, s, total):
        updates, new_state = opt.update(total, s, f)
        new_f = optax.apply_updates(f, updates)
        norms = {k: (optax.tree.norm(total[k]), optax.tree.norm(updates[k]), optax.tree.norm(new_f[k]))
                 for k in f}
        return new_f, new_state, (optax.tree.norm(total), optax.tree.norm(updates), norms)

    @jax.jit
    def accumulate(total, grad, denom):
        return jax.tree.map(lambda a, b: a + b / denom, total, grad)

    def log(name, value, split, index):
        metrics.log("grpo", name, value, split, index)
        writer.add_scalar(f"{split}/{name}", value, index)

    concurrency = args.rollout_concurrency

    def sample(rows, repeats, split, index):
        samples = []
        requested = [row for row in rows for _ in range(repeats)]
        for offset in range(0, len(requested), concurrency):
            batch = requested[offset:offset + concurrency]
            result = rollout.generate(None, sampling, prompt_token_ids=[r["ids"] for r in batch])
            if result.logprobs is None or len(result.tokens) != len(batch):
                raise RuntimeError("Rollout responses or token probabilities missing")
            scores = qft_reward(batch, result.text, [r["verifier"] for r in batch])
            path = output / f"{split}-{index:05d}-{offset:05d}.jsonl.gz"
            with gzip.open(path, "wt") as file:
                for row, tokens, old, reward, completion in zip(
                    batch, result.tokens, result.logprobs, scores, result.text, strict=True
                ):
                    old = np.asarray(old, dtype=np.float32)
                    if not len(tokens) or len(tokens) > args.max_completion or old.shape != (len(tokens),) or not np.all(np.isfinite(old)):
                        raise ValueError("Invalid rollout token scores")
                    truncated = len(tokens) == args.max_completion and int(tokens[-1]) != tokenizer.eos_token_id
                    record = {"key": row["key"], "policy_step": index - (split == "train"),
                              "tokens": np.asarray(tokens).tolist(), "logprobs": old.tolist(),
                              "text": completion, "reward": reward, "truncated": truncated,
                              "extraction_failed": not bool(code_block(completion))}
                    file.write(json.dumps(record) + "\n")
                    samples.append((row["ids"], tokens, old, reward, truncated, record["extraction_failed"]))
            archive.upload(path)
            if archive.cloud:
                path.unlink()
            archive.upload(archive.write_json("sampling-progress.json", {
                "split": split, "step": index, "completed": len(samples), "requested": len(requested),
                "last_group_mean_reward": float(np.mean(scores)), "last_shard": str(path.relative_to(archive.local)),
            }))
        return samples

    def summarize(samples, split, index):
        scores = np.array([s[3] for s in samples])
        ntokens = sum(len(s[1]) for s in samples)
        nll = -sum(s[2].sum(dtype=np.float64) for s in samples) / ntokens
        for name, value in {
            "reward_mean": scores.mean(), "completions": len(samples), "generated_tokens": ntokens,
            "completion_nll": nll, "rollout_perplexity": math.exp(nll),
            "truncations": sum(s[4] for s in samples), "extraction_failures": sum(s[5] for s in samples),
        }.items():
            log(name, value, split, index)
        return scores

    with ocp.StandardCheckpointer() as checkpointer, SummaryWriter(str(archive.local / "tensorboard")) as writer:
        if args.resume_from:
            source = resume_checkpoint(args.resume_from)
            restored = checkpointer.restore(source, snapshot())
            step, factors, state, best = (restored[k] for k in ("step", "adapters", "optimizer", "best_mean"))
            state = _replicate_scalars(state, _tree_mesh(factors))
            step, best = int(step), float(best)
            if step >= args.steps:
                raise ValueError("--steps is an absolute target and must exceed the restored step")
            saved_best = source.parent.parent / "best.json"
            if saved_best.is_file():
                record = json.loads(saved_best.read_text())
                if record["step"] <= step and record["mean"] >= best:
                    best = record["mean"]
                    archive.upload(archive.write_json("best.json", record))
            sync()
            if args.eval_every > 0 and step > 0 and step % args.eval_every == 0:
                prior_val = source.parent.parent / f"validation-{step:05d}.json"
                if not prior_val.is_file():
                    q_batch = max(1, concurrency // args.eval_generations)
                    means = []
                    for start in range(0, len(val), q_batch):
                        chunk = val[start:start + q_batch]
                        evaluation = sample(chunk, args.eval_generations, f"val-{start:02d}", step)
                        for q_idx in range(len(chunk)):
                            q_scores = [s[3] for s in evaluation[q_idx * args.eval_generations:(q_idx + 1) * args.eval_generations]]
                            means.append(float(np.mean(q_scores)))
                    score = float(np.mean(means))
                    log(f"mean_at_{args.eval_generations}", score, "validation", step)
                    archive.upload(archive.write_json(f"validation-{step:05d}.json", {
                        "step": step, "attempts_per_question": args.eval_generations, "mean": score,
                        "question_means": {row["key"]: mean for row, mean in zip(val, means, strict=True)},
                    }))
                    writer.flush()
                    archive.publish()
                    if score > best:
                        best = score
                        archive.upload(archive.write_json("best.json", {"mean": best, "step": step,
                                                                      "checkpoint": str(source)}))
        if args.profile_tpu:
            from universetuner.qft.tpu_profile import profile

            concurrency = profile(args, archive, sampling, rollout, train, base, other,
                                  factors, gradient, sync)
        replayed = False
        while step < args.steps:
            previous = time.monotonic()
            step += 1
            rows = [train[i] for i in batch_indices(step, args.batch_size, len(train), args.seed)]
            if getattr(args, "replay_rollouts", None) and not replayed:
                samples = replay_rollouts(args.replay_rollouts, rows, args.generations, step,
                                          args, tokenizer, archive, output)
                replayed = True
            else:
                samples = sample(rows, args.generations, "train", step)
            rewards = summarize(samples, "train", step).reshape(args.batch_size, args.generations)
            advantage = (rewards - rewards.mean(axis=1, keepdims=True)) / (rewards.std(axis=1, keepdims=True) + 1e-6)
            rollout.release_for_training(free_weights=True, src_state=base)
            rollout_seconds = time.monotonic() - previous
            clipped_tokens = scored_tokens = 0
            log_ratio_sum = 0.
            for row, group in zip(rows, rewards, strict=True):
                log(f"reward_by_problem/{row['key']}", group.mean(), "train", step)
            active = [
                (sample_row, float(adv))
                for sample_row, adv in zip(samples, advantage.ravel(), strict=True)
                if adv != 0 or (step == 1 and sample_row is samples[0])
            ]
            dp = args.chips // args.tp

            def eval_chunk(items, denom):
                nonlocal clipped_tokens, log_ratio_sum, scored_tokens
                total_grad = jax.tree.map(jnp.zeros_like, factors)
                chunk_loss = 0.
                if dp == 1:
                    for sample_row, adv in items:
                        prompt, response, old, *_ = sample_row
                        size = len(prompt) + len(response)
                        width = min(2 ** (size - 1).bit_length(), cfg_width(args))
                        tokens = np.zeros(width, np.int32)
                        tokens[:size] = np.concatenate((prompt, response))
                        mask = np.zeros(width - 1, bool)
                        mask[len(prompt) - 1:size - 1] = True
                        logp = np.zeros(width - 1, np.float32)
                        logp[mask] = old
                        (loss, (clipped, log_ratio)), grad = gradient(factors, base, other, tokens, mask, logp, np.float32(adv))
                        clipped_tokens += int(clipped)
                        log_ratio_sum += float(log_ratio)
                        scored_tokens += len(response)
                        total_grad = accumulate(total_grad, grad, denom)
                        chunk_loss += float(loss)
                    return total_grad, chunk_loss
                # Sort by total length so dp-way microbatches share compact widths.
                ordered = sorted(items, key=lambda pair: len(pair[0][0]) + len(pair[0][1]))
                for start in range(0, len(ordered), dp):
                    group = ordered[start:start + dp]
                    max_size = max(len(sr[0]) + len(sr[1]) for sr, _ in group)
                    width = max(512, min(2 ** (max_size - 1).bit_length(), cfg_width(args)))
                    tokens = np.zeros((dp, width), np.int32)
                    mask = np.zeros((dp, width - 1), bool)
                    logp = np.zeros((dp, width - 1), np.float32)
                    advs = np.zeros(dp, np.float32)
                    weights = np.zeros(dp, np.float32)
                    for slot, (sample_row, adv) in enumerate(group):
                        prompt, response, old, *_ = sample_row
                        size = len(prompt) + len(response)
                        tokens[slot, :size] = np.concatenate((prompt, response))
                        mask[slot, len(prompt) - 1:size - 1] = True
                        logp[slot, len(prompt) - 1:size - 1] = old
                        advs[slot] = adv
                        weights[slot] = 1.0
                        scored_tokens += len(response)
                    (loss, (clipped, log_ratio)), grad = gradient(factors, base, other, tokens, mask, logp, advs, weights)
                    clipped_tokens += int(clipped)
                    log_ratio_sum += float(log_ratio)
                    total_grad = accumulate(total_grad, grad, denom)
                    chunk_loss += float(loss)
                return total_grad, chunk_loss

            ppo_epochs = getattr(args, "ppo_epochs", 1)
            mini_batches = getattr(args, "mini_batches", 1)
            multi_update = ppo_epochs > 1 or mini_batches > 1
            if not active:
                total = jax.tree.map(jnp.zeros_like, factors)
                factors, state, diagnostics = apply(factors, state, total)
                norm, update_norm, layer_norms = jax.device_get(diagnostics)
                loss_value = 0.
                updates = 1
            elif not multi_update:
                denom = np.float32(args.batch_size * args.generations)
                total, chunk_loss = eval_chunk(active, denom)
                loss_value = chunk_loss / len(samples)
                factors, state, diagnostics = apply(factors, state, total)
                norm, update_norm, layer_norms = jax.device_get(diagnostics)
                updates = 1
            else:
                loss_sum = 0.
                loss_count = 0
                norm_sum = 0.
                update_norm_sum = 0.
                updates = 0
                for epoch in range(ppo_epochs):
                    order = np.random.default_rng([args.seed, step, epoch]).permutation(len(active))
                    n_mb = min(mini_batches, len(active))
                    for chunk in np.array_split(order, n_mb):
                        chunk_items = [active[int(idx)] for idx in chunk]
                        denom = np.float32(len(chunk_items))
                        total, chunk_loss = eval_chunk(chunk_items, denom)
                        loss_sum += chunk_loss
                        loss_count += len(chunk_items)
                        factors, state, diagnostics = apply(factors, state, total)
                        mb_norm, mb_update_norm, layer_norms = jax.device_get(diagnostics)
                        if not np.isfinite(float(mb_norm)):
                            raise FloatingPointError("Nonfinite GRPO update")
                        norm_sum += float(mb_norm)
                        update_norm_sum += float(mb_update_norm)
                        updates += 1
                loss_value = loss_sum / max(1, loss_count)
                norm = norm_sum / max(1, updates)
                update_norm = update_norm_sum / max(1, updates)
            if not np.isfinite(float(norm)) or not np.isfinite(loss_value):
                raise FloatingPointError("Nonfinite GRPO update")
            log("optimizer_updates", updates, "train", step)
            for name, value in {
                "update_norm": update_norm, "learning_rate": args.learning_rate,
                "scored_tokens": scored_tokens, "rollout_and_verification_seconds": rollout_seconds,
                "actor_seconds": time.monotonic() - previous - rollout_seconds,
                "chip_seconds": args.chips * (time.monotonic() - previous),
                "group_reward_std_mean": rewards.std(axis=1).mean(),
                "all_wrong_groups": (rewards.sum(axis=1) == 0).sum(),
                "all_correct_groups": (rewards.sum(axis=1) == args.generations).sum(),
            }.items():
                log(name, value, "train", step)
            if scored_tokens:
                log("scored_token_clip_fraction", clipped_tokens / scored_tokens, "train", step)
                log("scored_token_mean_log_ratio", log_ratio_sum / scored_tokens, "train", step)
            for layer, values in layer_norms.items():
                for name, val_norm in zip(("gradient_norm", "update_norm", "adapter_norm"), values, strict=True):
                    log(f"{name}/{layer}", val_norm, "train", step)
            log("policy_loss", loss_value, "train", step)
            log("gradient_norm", float(norm), "train", step)
            log("mixed_reward_groups", (rewards.std(axis=1) > 0).sum(), "train", step)
            log("step_seconds", time.monotonic() - previous, "train", step)
            evaluate = args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps)
            duration = time.monotonic() - previous
            timed = time.time() + duration >= deadline
            path = f"{root}/checkpoints/{step}"
            save = not args.no_checkpoints and (step == 1 or step % args.save_every == 0 or step == args.steps or timed or evaluate)
            if save:
                checkpointer.save(f"{root}/gradients/{step}", total)
                checkpointer.wait_until_finished()
                checkpointer.save(path, snapshot())
                checkpointer.wait_until_finished()
            writer.flush()
            archive.publish()
            archive.upload(archive.write_json("progress.json", {"optimizer_step": step, "target": args.steps,
                "policy_loss": loss_value, "checkpoint": path if save else None,
                "step_seconds": duration, "stopped_for_time": timed and step < args.steps}))
            logging.info("Easy GRPO step %d/%d reward %.4f loss %.6g grad norm %.6g (%.1fs)",
                         step, args.steps, rewards.mean(), loss_value, float(norm), duration)
            if not timed and (evaluate or step < args.steps):
                sync()
            if evaluate and not timed:
                # Batch validation questions up to rollout concurrency so all TPU chips stay saturated.
                q_batch = max(1, concurrency // args.eval_generations)
                means = []
                for start in range(0, len(val), q_batch):
                    chunk = val[start:start + q_batch]
                    evaluation = sample(chunk, args.eval_generations, f"val-{start:02d}", step)
                    for q_idx in range(len(chunk)):
                        q_scores = [s[3] for s in evaluation[q_idx * args.eval_generations:(q_idx + 1) * args.eval_generations]]
                        means.append(float(np.mean(q_scores)))
                score = float(np.mean(means))
                log(f"mean_at_{args.eval_generations}", score, "validation", step)
                archive.upload(archive.write_json(f"validation-{step:05d}.json", {
                    "step": step, "attempts_per_question": args.eval_generations, "mean": score,
                    "question_means": {row["key"]: mean for row, mean in zip(val, means, strict=True)},
                }))
                writer.flush()
                archive.publish()
                if score > best:
                    best = score
                    archive.upload(archive.write_json("best.json", {"mean": best, "step": step,
                                                                  "checkpoint": path if save else None}))
            if timed and step < args.steps:
                archive.final_state = "time_limit"
                break


def cfg_width(args):
    return math.ceil((args.max_prompt + args.max_completion) / 512) * 512
