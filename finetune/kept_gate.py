"""Locate benchmark voice-score files so they stay out of a kept run."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from benchmark.voice import DEFAULT_MODEL, DEFAULT_PLOTS, DEFAULT_REPORT

DATASET_ROOT = Path("/mnt/data/datasets/ornith-paper")
CHECKPOINT_ROOT = Path("/mnt/data/local_llm_model/paper_writier_checkpoints")
REPO_ROOT = Path(__file__).resolve().parents[1]
_VOICE_SOURCE = (REPO_ROOT / "benchmark" / "voice.py").resolve()
_SCORE_MARK = "style_auroc"
_CONTENT_SUFFIXES = {".json", ".md"}
_MAX_CONTENT_BYTES = 32 * 1024 * 1024


def _live_roots() -> list[Path]:
    roots = [DATASET_ROOT, CHECKPOINT_ROOT, REPO_ROOT]
    for path in (DEFAULT_REPORT, DEFAULT_MODEL, DEFAULT_PLOTS):
        parent = Path(path).resolve().parent
        if not any(parent == root or parent.is_relative_to(root) for root in roots):
            roots.append(parent)
    return roots


def _contains_score_mark(path: Path) -> bool:
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size > _MAX_CONTENT_BYTES:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return _SCORE_MARK in text


def _is_score_artifact(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        if path.resolve() == _VOICE_SOURCE:
            return False
    except OSError:
        return False
    name = path.name
    if name in {"voice_report.json", "voice_generations.jsonl"}:
        return True
    if name.startswith("voice_") and name.endswith(".npz"):
        return True
    if "paper_voice" in path.parts:
        return True
    if path.suffix.lower() in _CONTENT_SUFFIXES and _contains_score_mark(path):
        return True
    return False


def benchmark_score_artifacts(roots: Sequence[Path] | None = None) -> list[Path]:
    """Return voice-score files under the given roots.

    With no roots, search the paper dataset, the checkpoint root, the
    universetuner repo, and the voice module's default report, model, and
    plot directories when those sit somewhere else. The voice module source
    is not a score file.
    """
    search_roots = [Path(root) for root in roots] if roots is not None else _live_roots()
    found: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name != ".git"]
            for name in filenames:
                path = Path(dirpath) / name
                if _is_score_artifact(path):
                    found.add(path.resolve())
    return sorted(found)
