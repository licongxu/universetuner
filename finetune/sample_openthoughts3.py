"""Draw a fixed 10,000-row sample of OpenThoughts3-1.2M and repeat it for 5 epochs.

The sample is a seeded reservoir over the train split, so the same 10,000 rows
come out every time. Each epoch is then shuffled with seed, seed+1, ... and
written in order. MaxText streams this file once (num_epoch stays 1) because
its multi-epoch shuffle path cannot concatenate a streaming dataset.
"""

import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 0
SAMPLE_SIZE = 10_000
EPOCHS = 5
DATASET = "open-thoughts/OpenThoughts3-1.2M"
OUT_DIR = Path("/mnt/data/datasets")
SAMPLE_PATH = OUT_DIR / "openthoughts3_10k_seed0.jsonl"
TRAIN_PATH = OUT_DIR / "openthoughts3_10k_seed0_5epochs.jsonl"
INDEX_PATH = OUT_DIR / "openthoughts3_10k_seed0_indices.json"


def reservoir_sample():
    rng = random.Random(SEED)
    chosen = []
    dataset = load_dataset(DATASET, split="train", streaming=True)
    for index, row in enumerate(dataset):
        item = {"index": index, "conversations": row["conversations"]}
        if index < SAMPLE_SIZE:
            chosen.append(item)
        else:
            slot = rng.randrange(index + 1)
            if slot < SAMPLE_SIZE:
                chosen[slot] = item
        if index % 50_000 == 0:
            print(f"scanned {index:,} rows", flush=True)
    print(f"scanned {index + 1:,} rows, kept {len(chosen):,}", flush=True)
    return chosen


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chosen = reservoir_sample()
    chosen.sort(key=lambda item: item["index"])
    with SAMPLE_PATH.open("w", encoding="utf-8") as sample_file:
        for item in chosen:
            sample_file.write(json.dumps({"conversations": item["conversations"]}, ensure_ascii=False) + "\n")
    INDEX_PATH.write_text(json.dumps([item["index"] for item in chosen]), encoding="utf-8")

    with TRAIN_PATH.open("w", encoding="utf-8") as train_file:
        for epoch in range(EPOCHS):
            order = list(range(SAMPLE_SIZE))
            random.Random(SEED + epoch).shuffle(order)
            for row_index in order:
                train_file.write(
                    json.dumps({"conversations": chosen[row_index]["conversations"]}, ensure_ascii=False) + "\n"
                )
    print(f"wrote {SAMPLE_PATH}")
    print(f"wrote {TRAIN_PATH} ({SAMPLE_SIZE * EPOCHS:,} rows)")


if __name__ == "__main__":
    main()
