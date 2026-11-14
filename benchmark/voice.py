"""Benchmark scientific correctness and human-like wording on held-out papers.

Style is a closed-class feature classifier fit on the train papers.
Correctness is number F1 and claim coverage against the notes.
Neither score uses an embedding.

    python -m benchmark.voice
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark.voice_style import (
    FEATURE_NAMES,
    auroc,
    cliche_rate,
    correctness,
    fit_logistic,
    predict_proba,
    style_vector,
)

DEFAULT_TRAIN = Path("/mnt/data/datasets/ornith-paper/train.jsonl")
DEFAULT_ROWS = Path("/mnt/data/datasets/ornith-paper/benchmark.jsonl")
DEFAULT_REPORT = Path("/mnt/data/datasets/ornith-paper/voice_report.json")
DEFAULT_PLOTS = Path(__file__).resolve().parents[1] / "benchmark_results" / "paper_voice"
DEFAULT_MODEL = Path("/mnt/data/datasets/ornith-paper/voice_style_model.npz")


def load_rows(path: Path) -> list[dict]:
    """Read the holdout jsonl. Each row needs both paragraphs."""
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stack_style(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Human rows are labeled 1 and slop rows are labeled 0."""
    vectors = np.vstack(
        [style_vector(str(row["paragraph"])) for row in rows]
        + [style_vector(str(row["ai_slop_paragraph"])) for row in rows]
    )
    labels = np.concatenate([np.ones(len(rows)), np.zeros(len(rows))])
    return vectors, labels


def evaluate(train_rows: list[dict], test_rows: list[dict]) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Fit on train papers and score the holdout. Returns the report and holdout probabilities."""
    train_papers = {str(row["pdf"]) for row in train_rows}
    test_papers = {str(row["pdf"]) for row in test_rows}
    if train_papers & test_papers:
        raise ValueError("Train and holdout share papers.")
    features, labels = stack_style(train_rows)
    weights, bias, mean, scale = fit_logistic(features, labels)
    human = np.vstack([style_vector(str(row["paragraph"])) for row in test_rows])
    slop = np.vstack([style_vector(str(row["ai_slop_paragraph"])) for row in test_rows])
    human_probability = predict_proba(human, weights, bias, mean, scale)
    slop_probability = predict_proba(slop, weights, bias, mean, scale)
    scores = np.concatenate([human_probability, slop_probability])
    score_labels = np.concatenate([np.ones(len(test_rows)), np.zeros(len(test_rows))])
    cliche_scores = np.concatenate(
        [
            np.array([-cliche_rate(str(row["paragraph"])) for row in test_rows]),
            np.array([-cliche_rate(str(row["ai_slop_paragraph"])) for row in test_rows]),
        ]
    )
    order = np.argsort(np.abs(weights))[::-1][:12]
    report: dict[str, object] = {
        "train_rows": len(train_rows),
        "train_papers": len(train_papers),
        "holdout_rows": len(test_rows),
        "holdout_papers": len(test_papers),
        "style_auroc": auroc(scores, score_labels),
        "cliche_auroc": auroc(cliche_scores, score_labels),
        "style_probability": {
            "human_median": float(np.median(human_probability)),
            "slop_median": float(np.median(slop_probability)),
        },
        "human_correctness": _correctness_summary(test_rows, "paragraph"),
        "slop_correctness": _correctness_summary(test_rows, "ai_slop_paragraph"),
        "largest_weights": [
            {"feature": FEATURE_NAMES[int(index)], "weight": float(weights[int(index)])} for index in order
        ],
    }
    fitted = {"weights": weights, "bias": bias, "mean": mean, "scale": scale}
    return report, human_probability, slop_probability, fitted


def score_texts(rows: list[dict], texts: list[str], fitted: dict[str, np.ndarray | float]) -> dict[str, float | int | None]:
    """Score any later model output against the notes on the same rows.

    ``texts[i]`` is the paragraph written for ``rows[i]``. The style model is
    the one fit on the train papers. Correctness does not use that model.
    """
    if len(texts) != len(rows):
        raise ValueError(f"{len(texts)} texts for {len(rows)} rows.")
    vectors = np.vstack([style_vector(text) for text in texts])
    probability = predict_proba(
        vectors,
        np.asarray(fitted["weights"]),
        float(fitted["bias"]),
        np.asarray(fitted["mean"]),
        np.asarray(fitted["scale"]),
    )
    scored = [correctness(text, row.get("structured_notes") or {}) for text, row in zip(texts, rows)]
    return {
        "rows": len(rows),
        "style_probability_median": float(np.median(probability)),
        **_summarize_correctness(scored),
    }


def plot_scores(
    human_probability: np.ndarray,
    slop_probability: np.ndarray,
    test_rows: list[dict],
    out_dir: Path,
) -> list[Path]:
    """Write English histograms for wording probability and number precision."""
    out_dir.mkdir(parents=True, exist_ok=True)
    style_path = out_dir / "style_probability.png"
    _histogram(
        human_probability,
        slop_probability,
        "Predicted probability of human wording",
        style_path,
    )
    precision_path = out_dir / "number_precision.png"
    human_precision, slop_precision = _precision_arrays(test_rows)
    _histogram(human_precision, slop_precision, "Fraction of numbers that appear in the notes", precision_path)
    return [style_path, precision_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark wording and scientific correctness.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--plots", type=Path, default=DEFAULT_PLOTS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--generations", type=Path, default=None)
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args(argv)
    train_rows = load_rows(args.train)
    test_rows = load_rows(args.rows)
    report, human_probability, slop_probability, fitted = evaluate(train_rows, test_rows)
    _save_model(args.model, fitted)
    if args.generations is not None:
        report["generation_score"] = _score_generation_file(test_rows, args.generations, args.text_field, fitted)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    paths = plot_scores(human_probability, slop_probability, test_rows, args.plots)
    print(_format_report(report))
    print(f"wrote {args.report}")
    for path in paths:
        print(f"wrote {path}")
    return 0


def _histogram(human: np.ndarray, slop: np.ndarray, xlabel: str, path: Path) -> None:
    finite = np.concatenate([human[np.isfinite(human)], slop[np.isfinite(slop)]])
    bins = np.linspace(float(finite.min()), float(finite.max()), 30)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(human[np.isfinite(human)], bins=bins, density=True, alpha=0.55, label="Human", color="#243036")
    ax.hist(slop[np.isfinite(slop)], bins=bins, density=True, alpha=0.55, label="Slop", color="#d85a30")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _correctness_summary(rows: list[dict], field: str) -> dict[str, float | int | None]:
    scored = [correctness(str(row[field]), row.get("structured_notes") or {}) for row in rows]
    return _summarize_correctness(scored)


def _summarize_correctness(scored: list[dict]) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {"rows": len(scored)}
    for key in ("number_recall", "number_precision", "claim_coverage"):
        values = [float(row[key]) for row in scored if row[key] is not None]
        summary[f"{key}_mean"] = float(sum(values) / len(values)) if values else None
        summary[f"{key}_n"] = len(values)
    extras = [row["has_extra_number"] for row in scored if row["has_extra_number"] is not None]
    summary["extra_number_fraction"] = float(sum(bool(flag) for flag in extras) / len(extras)) if extras else None
    summary["extra_number_n"] = len(extras)
    return summary


def _precision_arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    human = []
    slop = []
    for row in rows:
        notes = row.get("structured_notes") or {}
        human_score = correctness(str(row["paragraph"]), notes)["number_precision"]
        slop_score = correctness(str(row["ai_slop_paragraph"]), notes)["number_precision"]
        if human_score is not None and slop_score is not None:
            human.append(float(human_score))
            slop.append(float(slop_score))
    return np.asarray(human, dtype=np.float64), np.asarray(slop, dtype=np.float64)


def _save_model(path: Path, fitted: dict[str, np.ndarray | float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        weights=np.asarray(fitted["weights"]),
        bias=np.float64(fitted["bias"]),
        mean=np.asarray(fitted["mean"]),
        scale=np.asarray(fitted["scale"]),
    )


def _score_generation_file(rows: list[dict], path: Path, text_field: str, fitted: dict) -> dict:
    by_id = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        by_id[str(record["synthetic_id"])] = str(record[text_field])
    missing = [str(row.get("synthetic_id")) for row in rows if str(row.get("synthetic_id")) not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} holdout rows have no generation.")
    texts = [by_id[str(row["synthetic_id"])] for row in rows]
    return score_texts(rows, texts, fitted)


def _format_report(report: dict) -> str:
    probability = report["style_probability"]
    human = report["human_correctness"]
    slop = report["slop_correctness"]
    lines = [
        f"train {report['train_rows']} rows / {report['train_papers']} papers",
        f"holdout {report['holdout_rows']} rows / {report['holdout_papers']} papers",
        f"style AUROC {report['style_auroc']:.4f}",
        f"P(human) median human {probability['human_median']:.4f} slop {probability['slop_median']:.4f}",
        (
            "human numbers "
            f"recall {_fmt(human['number_recall_mean'])} "
            f"precision {_fmt(human['number_precision_mean'])} "
            f"extra {_fmt(human['extra_number_fraction'])}"
        ),
        (
            "slop numbers "
            f"recall {_fmt(slop['number_recall_mean'])} "
            f"precision {_fmt(slop['number_precision_mean'])} "
            f"extra {_fmt(slop['extra_number_fraction'])}"
        ),
        (
            "claim coverage "
            f"human {_fmt(human['claim_coverage_mean'])} "
            f"slop {_fmt(slop['claim_coverage_mean'])}"
        ),
    ]
    return "\n".join(lines)


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    return f"{float(value):.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
