"""Command line for local LLM evals."""

import argparse
from pathlib import Path

from benchmark.client import InferenceClient
from benchmark.evaluate import evaluate_gpqa
from benchmark.loading import DEFAULT_GPQA_PATH
from benchmark.reporting import format_report, result_path, write_scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval_gpqa",
        description="Score GPQA Diamond against a running local model server.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL (default: %(default)s)",
    )
    parser.add_argument("--model", default="gemma-4-E2B-it", help="Served model name")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_GPQA_PATH,
        help="GPQA Diamond CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of questions to score (default: %(default)s)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Score every row in the CSV",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for row sampling and choice shuffle only (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "Optional completion cap. Omit it to generate until the model "
            "stops or the server context window is full."
        ),
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable Gemma thinking mode. The published GPQA table uses thinking.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="How many questions to send at once (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "JSON path for scores. Default is "
            "benchmark_results/gpqa_diamonds/<model>_n<count>_c<concurrency>_seed<seed>_<utc>.json. "
            "Question text is not written."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    limit = None if args.all else args.limit
    client = InferenceClient(
        base_url=args.base_url,
        model=args.model,
        enable_thinking=not args.no_thinking,
        concurrency=args.concurrency,
    )
    run = evaluate_gpqa(
        client,
        data_path=args.data,
        limit=limit,
        seed=args.seed,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
    )
    print(format_report(run))
    output = args.output or result_path(
        model=args.model,
        count=len(run.scores),
        concurrency=args.concurrency,
        seed=args.seed,
        max_tokens=args.max_tokens,
        thinking=not args.no_thinking,
    )
    write_scores(
        output,
        run,
        meta={
            "model": args.model,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "enable_thinking": not args.no_thinking,
            "limit": "all" if args.all else args.limit,
        },
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
