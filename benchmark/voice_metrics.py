"""Automatic scores for paper-paragraph voice.

Content is set overlap of numbers from the notes.
Style is the gap in sentence-length distribution and lexical diversity
against the other human paragraphs of the same paper.
MAUVE compares two sets of embeddings after a shared quantization.
Citations are not scored.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wasserstein_distance

_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_MATTR_WINDOW = 50


def section_bucket(section: object) -> str:
    """Collapse the long tail of section titles into three report buckets."""
    name = str(section or "").strip().lower()
    if name == "introduction":
        return "introduction"
    if name == "methods":
        return "methods"
    return "other"


def words(text: str) -> list[str]:
    """Lowercased word tokens. Digits stay attached to the number they spell."""
    return [token.lower() for token in _WORD.findall(text or "")]


def sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace."""
    body = (text or "").strip()
    if not body:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", body) if part.strip()]


def sentence_lengths(text: str) -> np.ndarray:
    """Word count of each sentence. Empty sentences are dropped."""
    lengths = [len(words(sentence)) for sentence in sentences(text)]
    kept = [length for length in lengths if length > 0]
    return np.asarray(kept, dtype=np.float64)


def sentence_length_std(text: str) -> float | None:
    """Standard deviation of sentence lengths, in words. Needs two sentences."""
    lengths = sentence_lengths(text)
    if len(lengths) < 2:
        return None
    return float(lengths.std())


def voice_features(text: str) -> dict[str, float | None]:
    """Surface features that separate human paragraphs from the slop rewrites.

    On the holdout, human paragraphs have the higher sentence-length standard
    deviation and the lower MATTR. Number overlap and embedding MAUVE do not.
    """
    return {"sentence_length_std": sentence_length_std(text), "mattr": mattr(text)}


def mattr(text: str, window: int = _MATTR_WINDOW) -> float | None:
    """Moving-average type-token ratio. Short texts use one window of their own length."""
    tokens = words(text)
    if not tokens:
        return None
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    scores = [
        len(set(tokens[start : start + window])) / window
        for start in range(len(tokens) - window + 1)
    ]
    return float(sum(scores) / len(scores))


def extract_numbers(text: str) -> set[str]:
    """Canonical digit strings. ``95%`` and ``95`` land on the same token.

    Digits glued to a name (``H0``) and unit exponents (``s-1``) are skipped.
    """
    cleaned = (text or "").replace("\u2212", "-").replace("\u2013", "-")
    found: set[str] = set()
    for match in _NUMBER.finditer(cleaned):
        start = match.start()
        if start > 0 and cleaned[start - 1].isalpha():
            continue
        if start >= 2 and cleaned[start - 1] == "-" and cleaned[start - 2].isalpha():
            continue
        found.add(_canonical_number(match.group()))
    return found


def note_numbers(notes: dict) -> set[str]:
    """Numbers named in ``facts_and_numbers``."""
    return extract_numbers(_flatten(notes.get("facts_and_numbers")))


def content_scores(text: str, notes: dict) -> dict[str, float | None]:
    """Recall and precision of note numbers.

    A rate is ``None`` when its denominator is empty.
    """
    wanted = note_numbers(notes)
    got = extract_numbers(text)
    return {
        "number_recall": _ratio(len(wanted & got), len(wanted)),
        "number_precision": _ratio(len(wanted & got), len(got)),
    }


def style_distance(text: str, references: list[str]) -> float | None:
    """``W1`` sentence-length gap plus the absolute MATTR gap.

    ``None`` when either side has no sentences. The reference pool is every
    other human paragraph from the same paper.
    """
    candidate = sentence_lengths(text)
    pooled = [sentence_lengths(reference) for reference in references]
    pooled = [lengths for lengths in pooled if len(lengths)]
    if len(candidate) == 0 or not pooled:
        return None
    reference_lengths = np.concatenate(pooled)
    length_gap = float(wasserstein_distance(candidate, reference_lengths))
    candidate_mattr = mattr(text)
    reference_mattr = mattr(" ".join(references))
    if candidate_mattr is None or reference_mattr is None:
        return None
    return length_gap + abs(candidate_mattr - reference_mattr)


def references_by_row(pdfs: list[str], human_texts: list[str]) -> list[list[str]]:
    """Other human paragraphs of the same paper. The row itself is excluded."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, pdf in enumerate(pdfs):
        grouped[pdf].append(index)
    pools: list[list[str]] = []
    for index, pdf in enumerate(pdfs):
        pools.append([human_texts[other] for other in grouped[pdf] if other != index])
    return pools


def summarize_content(scores: list[dict[str, float | None]]) -> dict[str, float | None]:
    """Mean of each content rate, skipping rows whose denominator was empty."""
    summary: dict[str, float | None] = {}
    for key in ("number_recall", "number_precision"):
        values = [row[key] for row in scores if row[key] is not None]
        summary[key] = float(sum(values) / len(values)) if values else None
        summary[f"{key}_n"] = len(values)
    return summary


def paired_summary(human_values: list[float | None], other_values: list[float | None]) -> dict[str, float | int | None]:
    """Compare one feature on paired human and other texts. Rows with a missing value drop out."""
    pairs = [
        (float(human), float(other))
        for human, other in zip(human_values, other_values)
        if human is not None and other is not None and np.isfinite(human) and np.isfinite(other)
    ]
    if not pairs:
        return {
            "n": 0,
            "human_median": None,
            "other_median": None,
            "human_higher_fraction": None,
            "human_lower_fraction": None,
        }
    human = np.asarray([item[0] for item in pairs], dtype=np.float64)
    other = np.asarray([item[1] for item in pairs], dtype=np.float64)
    return {
        "n": len(pairs),
        "human_median": float(np.median(human)),
        "other_median": float(np.median(other)),
        "human_higher_fraction": float(np.mean(human > other)),
        "human_lower_fraction": float(np.mean(human < other)),
    }


def summarize_style(distances: list[float | None]) -> dict[str, float | None]:
    """Median style distance and how many rows had a reference pool."""
    values = [distance for distance in distances if distance is not None]
    if not values:
        return {"median": None, "n": 0}
    return {"median": float(np.median(np.asarray(values, dtype=np.float64))), "n": len(values)}


def mauve_from_features(
    left: np.ndarray,
    right: np.ndarray,
    *,
    seed: int = 25,
    pca_dim: int = 64,
) -> float:
    """MAUVE between two embedding sets. Higher means the sets are closer.

    Quantization follows the published recipe: L2-normalize, project, then
    k-means with ``k = n / 10``. Identical histograms score 1 because the
    divergence curve collapses to the single point (1, 1), whose trapezoid is 0.
    """
    if len(left) == 0 or len(right) == 0:
        raise ValueError("MAUVE needs at least one embedding on each side.")
    both = np.concatenate([np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)])
    both = _l2_normalize(both)
    if both.shape[1] > pca_dim:
        both = _project_pca(both, pca_dim)
    count = min(len(left), len(right))
    clusters = max(2, int(round(count / 10)))
    clusters = min(clusters, both.shape[0])
    labels = _kmeans(both, clusters, seed)
    left_hist = _histogram(labels[: len(left)], clusters)
    right_hist = _histogram(labels[len(left) :], clusters)
    return mauve_from_histograms(left_hist, right_hist)


def mauve_from_histograms(left: np.ndarray, right: np.ndarray, scale: float = 5.0) -> float:
    """Area under the divergence frontier of two discrete distributions."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("Histograms must share a binning.")
    if np.allclose(left, right):
        return 1.0
    weights = np.linspace(1e-6, 1 - 1e-6, 25)
    curve = np.array([_frontier_point(left, right, mix, scale) for mix in weights])
    order_x = np.argsort(curve[:, 0])
    order_y = np.argsort(curve[:, 1])
    return 0.5 * (
        _area(curve[order_x, 0], curve[order_x, 1]) + _area(curve[order_y, 1], curve[order_y, 0])
    )


def human_split_mauve(embeddings: np.ndarray, seed: int = 25) -> float:
    """Ceiling: MAUVE between two halves of the human embeddings."""
    if len(embeddings) < 4:
        raise ValueError("Need at least four human embeddings to split MAUVE.")
    order = np.random.default_rng(seed).permutation(len(embeddings))
    cut = len(order) // 2
    return mauve_from_features(embeddings[order[:cut]], embeddings[order[cut:]], seed=seed)


def _canonical_number(token: str) -> str:
    value = float(token)
    if value.is_integer():
        return str(int(value))
    return format(value, "f").rstrip("0").rstrip(".")


def _flatten(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_flatten(item) for item in value)
    if isinstance(value, dict):
        return "\n".join(_flatten(item) for item in value.values())
    return str(value)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _l2_normalize(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return features / norms


def _project_pca(features: np.ndarray, dim: int) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:dim].T


def _kmeans(features: np.ndarray, clusters: int, seed: int, iterations: int = 25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.empty((clusters, features.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, len(features)))
    centers[0] = features[first]
    closest = np.full(len(features), np.inf)
    for index in range(1, clusters):
        distance = ((features - centers[index - 1]) ** 2).sum(axis=1)
        closest = np.minimum(closest, distance)
        total = closest.sum()
        if total <= 0:
            centers[index] = features[int(rng.integers(0, len(features)))]
            continue
        pick = int(rng.choice(len(features), p=closest / total))
        centers[index] = features[pick]
    labels = np.zeros(len(features), dtype=np.int64)
    for _ in range(iterations):
        distance = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distance.argmin(axis=1)
        for index in range(clusters):
            members = labels == index
            if members.any():
                centers[index] = features[members].mean(axis=0)
            else:
                centers[index] = features[int(rng.integers(0, len(features)))]
    return labels


def _histogram(labels: np.ndarray, clusters: int) -> np.ndarray:
    counts = np.bincount(labels, minlength=clusters).astype(np.float64)
    total = counts.sum()
    if total <= 0:
        raise ValueError("Histogram received no labels.")
    return counts / total


def _kl(source: np.ndarray, target: np.ndarray) -> float:
    mask = source > 0
    return float(np.sum(source[mask] * np.log(source[mask] / target[mask])))


def _frontier_point(left: np.ndarray, right: np.ndarray, mix: float, scale: float) -> tuple[float, float]:
    mixed = mix * left + (1.0 - mix) * right
    return (math.exp(-scale * _kl(right, mixed)), math.exp(-scale * _kl(left, mixed)))


def _area(x_coords: np.ndarray, y_coords: np.ndarray) -> float:
    if len(x_coords) < 2 or float(np.max(x_coords) - np.min(x_coords)) < 1e-12:
        return 1.0 if float(np.mean(y_coords)) > 0.99 else 0.0
    return float(np.trapezoid(y_coords, x_coords))
