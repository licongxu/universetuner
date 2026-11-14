"""Hold out whole papers from the 10,000-row paragraph file.

A paper stays entirely in train or entirely in the later benchmark.
The benchmark file is not a training eval set.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from google.cloud import storage

SOURCE = "gs://lxu-hpc-backup-20261102/rds/agentic_paper_dataset/y_human_synthetic.qwen38.jsonl"
OUT_DIR = Path("/mnt/data/datasets/ornith-paper")
HOLDOUT_ROWS = 1000
SEED = 0
TRAIN_COLUMNS = ("structured_notes", "prev_context", "paragraph", "section", "input_style")


def choose_holdout(paper_rows: dict[str, int], target: int, seed: int) -> frozenset[str]:
    """Pick a subset of papers whose row count is the closest sum to `target`.

    Equal distances prefer the smaller side, so the train file stays at least
    as large as the requested complement. The shuffle only breaks ties.
    """
    if target < 0:
        raise ValueError(f"holdout target must be non-negative, got {target}")
    papers = list(paper_rows)
    random.Random(seed).shuffle(papers)
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for paper in papers:
        count = paper_rows[paper]
        if count <= 0:
            continue
        additions: list[tuple[int, tuple[str, ...]]] = []
        for have, chosen in reachable.items():
            new = have + count
            if new not in reachable:
                additions.append((new, chosen + (paper,)))
        for new, chosen in additions:
            reachable[new] = chosen

    def rank(count: int) -> tuple[int, bool, bool]:
        return (abs(count - target), count > target, count == 0)

    best = min(reachable, key=rank)
    return frozenset(reachable[best])


def split_rows(
    rows: list[dict],
    *,
    target: int = HOLDOUT_ROWS,
    seed: int = SEED,
) -> tuple[list[dict], list[dict], dict]:
    """Return train rows, benchmark rows, and a manifest. Papers do not cross."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row["pdf"])] += 1
    holdout = choose_holdout(counts, target, seed)
    train = [row for row in rows if str(row["pdf"]) not in holdout]
    benchmark = [row for row in rows if str(row["pdf"]) in holdout]
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    train = [train[index] for index in order]
    manifest = {
        "seed": seed,
        "holdout_target_rows": target,
        "source_rows": len(rows),
        "train_rows": len(train),
        "benchmark_rows": len(benchmark),
        "train_papers": sorted(set(counts) - holdout),
        "benchmark_papers": sorted(holdout),
    }
    return train, benchmark, manifest


def read_jsonl(path: str) -> list[dict]:
    """Read a local jsonl file or a gs:// object."""
    if path.startswith("gs://"):
        text = _read_gcs(path)
    else:
        text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_split(out_dir: Path, train: list[dict], benchmark: list[dict], manifest: dict) -> None:
    """Write the two jsonl files and the paper-id manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "benchmark.jsonl", benchmark)
    (out_dir / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def write_config(train_rows: int, *, train_path: Path, out_path: Path) -> None:
    """Write the SFT config. The benchmark file is intentionally absent."""
    checkpoint_root = "/mnt/data/local_llm_model/paper_writier_checkpoints"
    columns = ", ".join(f'"{name}"' for name in TRAIN_COLUMNS)
    base = "/home/ext_andyxlcnb_gmail_com/software/maxtext/src/maxtext/configs/post_train/sft.yml"
    text = f"""# One pass over the paper-paragraph train split.
# benchmark.jsonl is held out for a later benchmark. It is not an eval file.
# eval_interval is -1, so MaxText does not build an eval iterator.
# steps matches one epoch at batch size 1. Change both together.
# LoRA on attention and the dense FFN. One epoch at batch size 1.

base_config: "{base}"

model_name: qwen3.5-9b
run_name: ornith-paper-sft-r16-a32-s2048-e1-qlora
dataset_type: hf
use_sft: true
sft_train_on_completion_only: true
packing: false

hf_path: json
hf_train_files: {train_path}
train_split: train
hf_eval_files: ''
hf_eval_split: ''
train_data_columns: [{columns}]
eval_data_columns: [{columns}]
formatting_func_path: finetune.papers.format_paper_paragraph
enable_data_shuffling: false
num_epoch: 1
eval_interval: -1

per_device_batch_size: 1
max_target_length: 2048
steps: {train_rows}

dtype: bfloat16
weight_dtype: bfloat16
grad_dtype: bfloat16
opt_type: adamw
learning_rate: 1.0e-4
lr_schedule_type: cosine
warmup_steps_fraction: 0.03
remat_policy: full
scan_layers: true
param_scan_axis: 0
use_multimodal: false
num_vocab_tiling: 8

lora:
  enable_lora: true
  lora_rank: 16
  lora_alpha: 32.0
  # nf4 base weights. LoRA adapters stay bf16. Tile 64 divides every
  # contracting dim in this dense stack (128, 256, 4096, 12288).
  lora_weight_qtype: nf4
  lora_tile_size: 64
  lora_module_path: "decoder/.*(attention/attention/(query|key|value|out)|attention/(in_proj_qkvz|in_proj_ba|out_proj)|mlp/(wi_0|wi_1|wo))"

base_output_directory: {checkpoint_root}
load_parameters_path: {checkpoint_root}/ornith-1.5-9b-maxtext/0/items
metrics_file: {checkpoint_root}/ornith-paper-sft-r16-a32-s2048-e1-qlora/metrics.jsonl
tokenizer_path: /mnt/data/local_llm_model/ornith-1.5-9b
enable_checkpointing: true
save_checkpoint_on_start: false
checkpoint_period: 3000
max_num_checkpoints_to_keep: 1
async_checkpointing: false
"""
    out_path.write_text(text, encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_gcs(uri: str) -> str:
    rest = uri[len("gs://") :]
    bucket_name, _, blob_name = rest.partition("/")
    blob = storage.Client().bucket(bucket_name).blob(blob_name)
    return blob.download_as_text(encoding="utf-8")


def main() -> None:
    rows = read_jsonl(SOURCE)
    train, benchmark, manifest = split_rows(rows, target=HOLDOUT_ROWS, seed=SEED)
    write_split(OUT_DIR, train, benchmark, manifest)
    config_path = Path(__file__).resolve().parent / "configs" / "sft_ornith_paper.yml"
    write_config(manifest["train_rows"], train_path=OUT_DIR / "train.jsonl", out_path=config_path)
    print(
        f"train {manifest['train_rows']} rows, "
        f"{len(manifest['train_papers'])} papers; "
        f"benchmark {manifest['benchmark_rows']} rows, "
        f"{len(manifest['benchmark_papers'])} papers"
    )
    print(f"wrote {OUT_DIR}")
    print(f"wrote {config_path}")


if __name__ == "__main__":
    main()
