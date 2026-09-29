"""Run a benchmark against a live inference server."""

from dataclasses import asdict, dataclass
from pathlib import Path

from benchmark.client import InferenceClient
from benchmark.gpqa import build_example
from benchmark.loading import load_gpqa, take_rows
from benchmark.scoring import extract_letter


@dataclass(frozen=True)
class Score:
    """Graded row. Question text is intentionally absent."""

    record_id: str
    domain: str
    pred: str | None
    gold: str
    correct: bool
    completion_tokens: int
    truncated: bool
    seconds: float
    tokens_per_s: float

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["seconds"] = round(self.seconds, 2)
        payload["tokens_per_s"] = round(self.tokens_per_s, 1)
        return payload


@dataclass(frozen=True)
class EvalRun:
    """Scores plus the wall-clock of the parallel batch."""

    scores: list[Score]
    wall_seconds: float
    requested_concurrency: int

    @property
    def achieved_concurrency(self) -> float:
        """Average number of requests in flight. Sum of request times over wall time."""
        if self.wall_seconds <= 0:
            return 0.0
        return sum(item.seconds for item in self.scores) / self.wall_seconds

    @property
    def aggregate_tokens_per_s(self) -> float:
        """Completion tokens from the whole batch divided by wall time."""
        if self.wall_seconds <= 0:
            return 0.0
        tokens = sum(item.completion_tokens for item in self.scores)
        return tokens / self.wall_seconds


def evaluate_gpqa(
    client: InferenceClient,
    *,
    data_path: Path | None = None,
    limit: int | None = 3,
    seed: int = 0,
    max_tokens: int | None = None,
    concurrency: int = 20,
) -> EvalRun:
    """Score GPQA Diamond. Requests run together, up to `concurrency` at once.

    With `max_tokens=None`, each reply runs until the model stops or the
    server context window is full.
    """
    frame = take_rows(load_gpqa(data_path), limit, seed)
    examples = [build_example(row, seed + int(index)) for index, row in frame.iterrows()]
    generations, wall_seconds = client.complete_many(
        [example.prompt for example in examples],
        max_tokens=max_tokens,
        concurrency=concurrency,
    )
    scores = []
    for example, generation in zip(examples, generations, strict=True):
        # The final answer is the text after the thinking channel. Use the
        # trace only when that answer was cut off before a letter.
        pred = extract_letter(generation.content) or extract_letter(generation.reasoning)
        scores.append(
            Score(
                record_id=example.record_id,
                domain=example.domain,
                pred=pred,
                gold=example.gold,
                correct=pred == example.gold,
                completion_tokens=generation.completion_tokens,
                truncated=generation.truncated,
                seconds=generation.seconds,
                tokens_per_s=generation.tokens_per_s,
            )
        )
    return EvalRun(
        scores=scores,
        wall_seconds=wall_seconds,
        requested_concurrency=concurrency,
    )


def accuracy(scores: list[Score]) -> float:
    if not scores:
        return 0.0
    return sum(item.correct for item in scores) / len(scores)


def mean_tokens_per_s(scores: list[Score]) -> float:
    if not scores:
        return 0.0
    return sum(item.tokens_per_s for item in scores) / len(scores)
