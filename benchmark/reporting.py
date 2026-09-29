"""Print and save eval scores without question text."""

from datetime import datetime, timezone
import json
import re
from pathlib import Path

from benchmark.evaluate import EvalRun, accuracy, mean_tokens_per_s

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmark_results" / "gpqa_diamonds"


def format_report(run: EvalRun) -> str:
    scores = run.scores
    header = (
        f"{'record_id':<22} {'domain':<12} {'pred':<4} {'gold':<4} "
        f"{'correct':<7} {'tokens':>6} {'seconds':>8} {'tok/s':>7}"
    )
    lines = [header]
    for item in scores:
        pred = item.pred or "-"
        lines.append(
            f"{item.record_id:<22} {item.domain:<12} {pred:<4} {item.gold:<4} "
            f"{str(item.correct):<7} {item.completion_tokens:>6} "
            f"{item.seconds:>8.2f} {item.tokens_per_s:>7.1f}"
        )
    truncated = sum(item.truncated for item in scores)
    lines.append(f"accuracy {accuracy(scores):.2f} on {len(scores)} questions")
    lines.append(f"truncated by context window: {truncated} of {len(scores)}")
    lines.append(
        f"aggregate {run.aggregate_tokens_per_s:.1f} tok/s over {run.wall_seconds:.2f}s"
    )
    lines.append(
        f"requested concurrency {run.requested_concurrency}, "
        f"achieved {run.achieved_concurrency:.1f}"
    )
    lines.append(f"mean per-request speed {mean_tokens_per_s(scores):.1f} tok/s")
    return "\n".join(lines)


def result_path(
    *,
    model: str,
    count: int,
    concurrency: int,
    seed: int,
    max_tokens: int | None,
    thinking: bool,
    when: datetime | None = None,
) -> Path:
    """Name a run by model, size, concurrency, seed, length policy, thinking, and UTC time."""
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"
    cap = f"t{max_tokens}" if max_tokens is not None else "fullctx"
    mode = "think" if thinking else "nothink"
    return (
        RESULTS_DIR
        / f"{safe_model}_n{count}_c{concurrency}_seed{seed}_{cap}_{mode}_{stamp}.json"
    )


def write_scores(path: Path, run: EvalRun, *, meta: dict | None = None) -> None:
    scores = run.scores
    payload = {
        "benchmark": "gpqa_diamond",
        "count": len(scores),
        "accuracy": round(accuracy(scores), 4),
        "truncated": sum(item.truncated for item in scores),
        "aggregate_tokens_per_s": round(run.aggregate_tokens_per_s, 1),
        "wall_seconds": round(run.wall_seconds, 2),
        "requested_concurrency": run.requested_concurrency,
        "achieved_concurrency": round(run.achieved_concurrency, 1),
        "mean_tokens_per_s": round(mean_tokens_per_s(scores), 1),
    }
    if meta:
        payload.update(meta)
    payload["scores"] = [item.as_dict() for item in scores]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
