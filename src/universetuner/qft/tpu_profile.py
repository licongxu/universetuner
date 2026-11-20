"""Measure the actual actor shape and compare warm throughput on the local slice."""

from dataclasses import replace
import time

import jax
import numpy as np


def device_memory():
    result = []
    for device in jax.local_devices():
        stats = device.memory_stats()
        result.append({"device": device.id, **{
            name: stats.get(name) for name in ("bytes_limit", "bytes_in_use", "peak_bytes_in_use")
        }})
    return result


def profile(args, archive, sampling, rollout, train, base, other, factors, gradient, sync):
    import optax
    from universetuner.qft.paper_grpo import cfg_width

    report = {"devices": [str(d) for d in jax.local_devices()], "rollout": []}
    rollout.release_for_training(free_weights=True, src_state=base)
    width = cfg_width(args)
    # Exercise the same gradient executable as training at its largest padded shape.
    # Probe gradients are discarded without touching the live optimizer.
    tokens = np.resize(np.asarray(train[0]["ids"], dtype=np.int32), width)
    mask = np.zeros(width - 1, bool)
    mask[args.max_prompt - 1:args.max_prompt - 1 + args.max_completion] = True
    inputs = (factors, base, other, tokens, mask, np.full(width - 1, -1.0, np.float32), np.float32(1.0))
    started = time.monotonic()
    program = gradient.lower(*inputs).compile()
    compile_seconds = time.monotonic() - started
    started = time.monotonic()
    (loss, _), grad = jax.block_until_ready(program(*inputs))
    execution_seconds = time.monotonic() - started
    grad_norm = float(jax.device_get(optax.tree.norm(grad)))
    loss_value = float(jax.device_get(loss))
    if not np.isfinite(grad_norm) or grad_norm <= 0 or not np.isfinite(loss_value):
        raise FloatingPointError(f"Invalid full-length actor probe: loss={loss_value}, grad_norm={grad_norm}")
    memory = program.memory_analysis()
    report["actor"] = {
        "padded_context": width, "completion_tokens": int(mask.sum()), "compile_seconds": compile_seconds,
        "execution_seconds": execution_seconds, "loss": loss_value, "gradient_norm": grad_norm,
        "device_memory": device_memory(),
        "compiled_memory": {key: getattr(memory, key) for key in
                            ("argument_size_in_bytes", "temp_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes")},
    }
    del loss, grad
    archive.upload(archive.write_json("tpu-profile.json", report))
    sync()
    short = replace(sampling, max_tokens_to_generate=min(128, args.max_completion))
    prompts = [r["ids"] for r in train[:args.batch_size] for _ in range(args.generations)]
    limit = min(args.rollout_concurrency, len(prompts))
    candidates = sorted({n for n in (32, 64, 128, limit) if n <= limit})
    for concurrent in candidates:
        # Warm the exact batch shape and every distinct prompt length before
        # measuring identical prompt and output token counts.
        warmup = [prompts[(i * len(prompts)) // concurrent] for i in range(concurrent)]
        rollout.generate(None, short, prompt_token_ids=warmup, ignore_eos=True)
        started = time.monotonic()
        count = 0
        for offset in range(0, len(prompts), concurrent):
            output = rollout.generate(None, short, prompt_token_ids=prompts[offset:offset + concurrent],
                                      ignore_eos=True)
            count += sum(map(len, output.tokens))
        seconds = time.monotonic() - started
        if count != len(prompts) * short.max_tokens_to_generate:
            raise RuntimeError("Throughput samples did not have the requested lengths")
        report["rollout"].append({
            "concurrency": concurrent, "tokens": count, "seconds": seconds,
            "tokens_per_second": count / seconds, "memory": device_memory(),
        })
        archive.upload(archive.write_json("tpu-profile.json", report))
    best = max(report["rollout"], key=lambda row: row["tokens_per_second"])
    report["selected_concurrency"] = best["concurrency"]
    archive.upload(archive.write_json("tpu-profile.json", report))
    return best["concurrency"]


def telemetry(archive, stop):
    """Persist ten-second per-chip samples, rotating the CSV each UTC hour."""
    import csv
    from datetime import datetime, timezone
    import logging
    from libtpu.sdk import tpumonitoring

    folder = archive.local / "telemetry"
    folder.mkdir(exist_ok=True)
    previous = None
    try:
        while not stop.is_set():
            now = datetime.now(timezone.utc)
            path = folder / (now.strftime("%Y%m%dT%H") + ".csv")
            if previous is not None and previous != path:
                archive.upload(previous)
            previous = path
            columns = ("hbm_capacity_usage", "hbm_capacity_total", "duty_cycle_pct", "tensorcore_util")
            samples = [tpumonitoring.get_metric(name).data() for name in columns]
            header = not path.exists()
            with path.open("a", newline="") as file:
                writer = csv.writer(file)
                if header:
                    writer.writerow(("utc", "chip", *columns))
                for chip, values in enumerate(zip(*samples, strict=True)):
                    writer.writerow((now.isoformat(), chip, *values))
            archive.upload(path)
            stop.wait(10)
    except Exception:
        logging.exception("TPU telemetry stopped")
