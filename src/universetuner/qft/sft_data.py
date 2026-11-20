"""Build MaxText chat SFT files from the VerifiableQFT rejection-sampled traces.

The upstream SFT files carry ``conversations``. MaxText reads a ``messages``
column and splits each round into prompt and completion with the model's chat
template, so the derivation, final answer and fenced Python stay in the
completion. Traces longer than the training context are dropped rather than
truncated, because a truncated trace loses the final answer and code.
"""

import gzip
import hashlib
import json
from pathlib import Path

from universetuner.qft.data import DIRECTORIES

TEACHERS = ("oss-120b", "qwen3-30b", "qwen3.5-122b", "combined")
SPLITS = {"train": "train", "validation": "val"}


def official_ids(root: Path, difficulty: str, split: str) -> set[str]:
    return {path.stem for path in (root / DIRECTORIES[difficulty] / split).glob("*.json")}


def read_traces(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def token_count(tokenizer, messages: list[dict]) -> tuple[int, int]:
    """Return the full and prompt token counts under the chat template."""
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    if not full.startswith(prompt):
        raise ValueError("The chat template does not extend the generation prompt")
    return len(tokenizer(full)["input_ids"]), len(tokenizer(prompt)["input_ids"])


def sft_name(teacher: str, difficulty: str, max_length: int) -> str:
    return f"sft-{teacher}-{difficulty}-L{max_length}"


def build_sft_data(
    root: Path, output: Path, tokenizer_path: Path, *, teacher: str, difficulty: str, max_length: int,
) -> dict:
    """Write train.jsonl, validation.jsonl and stats.json under ``output``.

    Train rows come only from official training problems and validation rows only
    from held-out problems. The validation traces are used for held-out loss.
    """
    import transformers

    if teacher not in TEACHERS or difficulty not in DIRECTORIES:
        raise ValueError(f"Choose a teacher in {TEACHERS} and a difficulty in {tuple(DIRECTORIES)}")
    stats_path = output / "stats.json"
    if stats_path.is_file():
        return json.loads(stats_path.read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_path))
    source = root / "sft" / teacher / difficulty
    official = {split: official_ids(root, difficulty, folder) for split, folder in SPLITS.items()}
    if official["train"] & official["validation"]:
        raise ValueError("Official train and validation problems overlap")
    output.mkdir(parents=True, exist_ok=True)
    stats = {
        "dataset_root": str(root), "teacher": teacher, "difficulty": difficulty,
        "max_length": max_length, "tokenizer": str(tokenizer_path),
        "official_problems": {split: len(ids) for split, ids in official.items()},
    }
    for split in SPLITS:
        rows = read_traces(source / f"{split}.jsonl.gz")
        kept, dropped, lengths, completion_tokens = [], 0, [], 0
        for row in rows:
            if row["difficulty"] != difficulty or row["problem_id"] not in official[split]:
                raise ValueError(f"{split} trace {row['difficulty']}/{row['problem_id']} is outside the official split")
            messages = [{"role": turn["role"], "content": turn["content"]} for turn in row["conversations"]]
            if [turn["role"] for turn in messages] != ["user", "assistant"]:
                raise ValueError(f"Unexpected roles in {row['problem_id']}")
            full, prompt = token_count(tokenizer, messages)
            if full > max_length:
                dropped += 1
                continue
            lengths.append(full)
            completion_tokens += full - prompt
            kept.append({
                "messages": messages, "key": f"{difficulty}/{row['problem_id']}",
                "model": row["model"], "attempt_number": row["attempt_number"],
            })
        target = output / f"{split}.jsonl"
        temporary = target.with_suffix(".jsonl.tmp")
        with temporary.open("w") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(target)
        lengths.sort()
        stats[split] = {
            "source_rows": len(rows), "rows": len(kept), "dropped_over_max_length": dropped,
            "problems": len({row["key"] for row in kept}),
            "source_problems": len({row["problem_id"] for row in rows}),
            "tokens": sum(lengths), "completion_tokens": completion_tokens,
            "median_tokens": lengths[len(lengths) // 2] if lengths else 0,
            "max_tokens": lengths[-1] if lengths else 0,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    if {row["key"] for row in map(json.loads, (output / "train.jsonl").open())} & {
        row["key"] for row in map(json.loads, (output / "validation.jsonl").open())
    }:
        raise ValueError("Train and validation traces share a problem")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def length_profile(root: Path, tokenizer_path: Path, *, teacher: str, difficulty: str) -> dict:
    """Report token-length percentiles for choosing a training context."""
    import numpy as np
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_path))
    rows = read_traces(root / "sft" / teacher / difficulty / "train.jsonl.gz")
    lengths = np.array([token_count(tokenizer, row["conversations"])[0] for row in rows])
    problems = np.array([row["problem_id"] for row in rows])
    profile = {"rows": len(rows), "tokens": int(lengths.sum()),
               "percentiles": {q: int(np.percentile(lengths, q)) for q in (50, 75, 90, 95, 98, 99, 100)}}
    profile["contexts"] = {
        length: {"rows": int((lengths <= length).sum()), "problems": len(set(problems[lengths <= length])),
                 "tokens": int(lengths[lengths <= length].sum())}
        for length in (4096, 8192, 12288, 16384, 20480, 24576, 32768)
    }
    return profile
