"""Score GPQA Diamond and MMLU-Pro one question at a time.

Each finished question is appended to a jsonl file. A later run with the
same --output skips ids that are already present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.client import InferenceClient
from benchmark.gpqa import build_example
from benchmark.loading import load_gpqa, take_rows
from benchmark.mmlu_pro import (
    build_prompt,
    extract_mmlu_pro_letter,
    load_mmlu_pro,
)
from benchmark.scoring import extract_letter

REPO_ROOT = Path(__file__).resolve().parents[1]


def _done_ids(path: Path, key: str) -> set[str]:
    if not path.is_file():
        return set()
    found: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                found.add(str(json.loads(line)[key]))
    return found


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _summarize(path: Path, key: str) -> dict:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    by_group: dict[str, list[bool]] = {}
    for row in rows:
        by_group.setdefault(str(row[key]), []).append(bool(row["correct"]))
    groups = {
        name: round(sum(flags) / len(flags), 4)
        for name, flags in sorted(by_group.items())
    }
    correct = sum(bool(row["correct"]) for row in rows)
    truncated = sum(bool(row["truncated"]) for row in rows)
    return {
        "count": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4) if rows else 0.0,
        "truncated": truncated,
        "by_group": groups,
    }


def score_items(
    client: InferenceClient,
    items: list[tuple[str, str, str, str]],
    output: Path,
    *,
    id_key: str,
    group_key: str,
    max_tokens: int | None,
) -> None:
    """items are (id, group, prompt, gold)."""
    finished = _done_ids(output, id_key)
    pending = [item for item in items if item[0] not in finished]
    print(
        f"RESUME done={len(finished)} pending={len(pending)} total={len(items)}",
        flush=True,
    )
    for index, (item_id, group, prompt, gold) in enumerate(pending, start=1):
        generation = client.complete(prompt, max_tokens=max_tokens)
        if id_key == "question_id":
            pred = extract_mmlu_pro_letter(generation.content) or extract_mmlu_pro_letter(
                generation.reasoning
            )
        else:
            pred = extract_letter(generation.content) or extract_letter(generation.reasoning)
        record = {
            id_key: item_id,
            group_key: group,
            "pred": pred,
            "gold": gold,
            "correct": pred == gold,
            "completion_tokens": generation.completion_tokens,
            "truncated": generation.truncated,
            "finish_reason": generation.finish_reason,
            "seconds": round(generation.seconds, 2),
        }
        _append(output, record)
        summary = _summarize(output, group_key)
        print(
            f"PROGRESS {len(finished) + index}/{len(items)} "
            f"id={item_id} pred={pred or '-'} gold={gold} "
            f"acc={summary['accuracy']:.4f} truncated={summary['truncated']} "
            f"tokens={generation.completion_tokens} seconds={generation.seconds:.1f}",
            flush=True,
        )
    summary = _summarize(output, group_key)
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE accuracy {summary['accuracy']:.4f} on {summary['count']} "
        f"truncated {summary['truncated']} wrote {output}",
        flush=True,
    )


def _gpqa_items(data: Path | None, limit: int | None, seed: int) -> list[tuple[str, str, str, str]]:
    frame = take_rows(load_gpqa(data), limit, seed)
    items = []
    for index, (_, row) in enumerate(frame.iterrows()):
        example = build_example(row, seed + index)
        items.append((example.record_id, example.domain, example.prompt, example.gold))
    return items


def _mmlu_items(
    directory: Path | None,
    limit: int | None,
    seed: int,
    shots: int,
) -> list[tuple[str, str, str, str]]:
    frame, validation = load_mmlu_pro(directory)
    frame = take_rows(frame, limit, seed)
    items = []
    for _, row in frame.iterrows():
        example = build_prompt(row, validation, k=shots)
        items.append((str(example.question_id), example.category, example.prompt, example.gold))
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score GPQA Diamond or MMLU-Pro.")
    parser.add_argument("benchmark", choices=("gpqa", "mmlu-pro"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="ornith-paper-dpo")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.concurrency != 1:
        raise SystemExit("this TPU serves one sequence; pass --concurrency 1")
    limit = None if args.all or args.limit is None and args.benchmark == "gpqa" else args.limit
    if args.benchmark == "mmlu-pro" and not args.all and args.limit is None:
        raise SystemExit("pass --all or --limit for MMLU-Pro")
    if args.benchmark == "gpqa" and not args.all and args.limit is None:
        limit = 3
    client = InferenceClient(
        base_url=args.base_url,
        model=args.model,
        enable_thinking=not args.no_thinking,
        concurrency=1,
        temperature=1.0,
        top_p=0.95,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
    )
    if args.benchmark == "gpqa":
        items = _gpqa_items(args.data, limit, args.seed)
        score_items(
            client,
            items,
            args.output,
            id_key="record_id",
            group_key="domain",
            max_tokens=args.max_tokens,
        )
    else:
        items = _mmlu_items(args.data, limit, args.seed, args.shots)
        score_items(
            client,
            items,
            args.output,
            id_key="question_id",
            group_key="category",
            max_tokens=args.max_tokens,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
