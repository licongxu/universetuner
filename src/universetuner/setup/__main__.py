"""Write one MaxText training job."""

from __future__ import annotations

import argparse
import sys

from universetuner.setup.job import (
    LocalModel,
    TrainingData,
    plan_dpo,
    plan_grpo,
    plan_gspo,
    plan_orpo,
    plan_ppo,
    plan_sft,
)
from universetuner.setup.paths import StorageError
from universetuner.setup.targets import ParameterScope, Part

_PLANNERS = {
    "sft": plan_sft,
    "dpo": plan_dpo,
    "orpo": plan_orpo,
    "grpo": plan_grpo,
    "gspo": plan_gspo,
    "ppo": plan_ppo,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="universetuner.setup",
        description="Write a MaxText training job. The dataset is not copied.",
    )
    parser.add_argument("method", choices=tuple(_PLANNERS))
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--hf-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--parameterization", choices=("full", "lora"), default="full")
    parser.add_argument(
        "--parts",
        default="",
        help="Comma-separated transformer parts: attention, ffn, block, embedding, norm.",
    )
    parser.add_argument("--pattern", default=None, help="Extra module regex for an architecture the named parts miss.")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--text-column", default="messages")
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--answer-column", default="answer")
    parser.add_argument("--chosen-column", default="chosen")
    parser.add_argument("--rejected-column", default="rejected")
    parser.add_argument("--formatting-func", default=None)
    parser.add_argument("--file-format", choices=("json", "parquet"), default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max-target-length", type=int, default=1024)
    args = parser.parse_args(argv)

    model = LocalModel(model_name=args.model_name, hf_path=args.hf_path, checkpoint=args.checkpoint)
    data = TrainingData(
        path=args.data,
        file_format=args.file_format,
        text_column=args.text_column,
        prompt_column=args.prompt_column,
        answer_column=args.answer_column,
        chosen_column=args.chosen_column,
        rejected_column=args.rejected_column,
        formatting_func=args.formatting_func,
    )
    parts = tuple(part.strip() for part in args.parts.split(",") if part.strip())
    scope = ParameterScope(
        mode=args.parameterization,
        parts=_checked_cli_parts(parts),
        pattern=args.pattern,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    try:
        plan = _PLANNERS[args.method](
            model,
            data,
            args.output_dir,
            scope=scope,
            run_name=args.run_name,
            steps=args.steps,
            max_target_length=args.max_target_length,
        )
    except StorageError as error:
        print(str(error), file=sys.stderr)
        return 2
    plan.write()
    print(plan.output_dir)
    print(" ".join(plan.command))
    for note in plan.notes:
        print(note)
    return 0


def _checked_cli_parts(parts: tuple[str, ...]) -> tuple[Part, ...]:
    allowed: tuple[Part, ...] = ("attention", "ffn", "block", "embedding", "norm")
    chosen: list[Part] = []
    for part in parts:
        if part not in allowed:
            raise SystemExit(f"Unknown transformer part {part!r}. Use one of {', '.join(allowed)}.")
        chosen.append(part)
    return tuple(chosen)


if __name__ == "__main__":
    raise SystemExit(main())
