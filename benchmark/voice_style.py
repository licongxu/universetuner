"""Style is a feature classifier. Scientific correctness is counted, not classified.

The style vector uses sentence rhythm and closed-class word rates. It does not
use an embedding, and it does not include content words or a slop-cliché list.
The classifier is fit on train papers only and scored on the held-out papers.
"""

from __future__ import annotations

import numpy as np

from benchmark.voice_metrics import content_scores, mattr, sentence_lengths, sentences, words

_FUNCTION_WORDS = (
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as",
    "into", "through", "during", "until", "against", "among", "between", "within",
    "without", "per", "via", "over", "under", "after", "before", "above", "below",
    "about", "upon", "and", "or", "but", "nor", "so", "yet", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it", "its",
    "we", "our", "which", "who", "whom", "not", "no", "than", "then", "also", "can",
    "may", "might", "have", "has", "had", "do", "does", "did", "such", "their",
    "they", "his", "her", "if", "while", "because", "since", "although", "however",
    "therefore", "thus", "hence", "where", "when", "there", "here", "both", "each",
    "all", "any", "some", "other", "more", "most", "less", "only", "same", "own",
    "should", "would", "could", "will", "shall", "must",
)
_INITIAL_WORDS = ("however", "therefore", "thus", "hence", "although", "we", "this", "in", "the", "for")
_RHYTHM_NAMES = (
    "log_sentence_count",
    "sentence_length_mean",
    "sentence_length_std",
    "short_sentence_fraction",
    "long_sentence_fraction",
    "mattr",
    "word_length_mean",
    "comma_per_sentence",
    "semicolon_per_sentence",
    "colon_per_sentence",
    "parenthesis_per_sentence",
    "dash_per_sentence",
)
_CLICHES = (
    "delve", "tapestry", "pivotal", "underscore", "multifaceted", "realm", "embark",
    "intricate", "showcasing", "highlighting", "furthermore", "moreover", "comprehensive",
    "crucial", "landscape", "nestled", "groundbreaking",
)
FEATURE_NAMES = list(_RHYTHM_NAMES) + [f"rate_{word}" for word in _FUNCTION_WORDS] + [
    f"initial_{word}" for word in _INITIAL_WORDS
]
_FUNCTION_INDEX = {word: index for index, word in enumerate(_FUNCTION_WORDS)}


def style_vector(text: str) -> np.ndarray:
    """Rhythm and closed-class rates. Content nouns are not features."""
    tokens = words(text)
    sentence_list = sentences(text)
    lengths = sentence_lengths(text)
    count = max(len(sentence_list), 1)
    token_count = max(len(tokens), 1)
    vector = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    vector[0] = np.log1p(len(sentence_list))
    if len(lengths):
        vector[1] = float(lengths.mean())
        vector[2] = float(lengths.std()) if len(lengths) > 1 else 0.0
        vector[3] = float(np.mean(lengths < 12))
        vector[4] = float(np.mean(lengths > 35))
    diversity = mattr(text)
    vector[5] = 0.0 if diversity is None else diversity
    if tokens:
        letter_lengths = np.asarray([len(token) for token in tokens], dtype=np.float64)
        vector[6] = float(letter_lengths.mean())
    body = text or ""
    vector[7] = body.count(",") / count
    vector[8] = body.count(";") / count
    vector[9] = body.count(":") / count
    vector[10] = (body.count("(") + body.count(")")) / count
    vector[11] = (body.count("-") + body.count("\u2014")) / count
    rates = vector[len(_RHYTHM_NAMES) : len(_RHYTHM_NAMES) + len(_FUNCTION_WORDS)]
    for token in tokens:
        index = _FUNCTION_INDEX.get(token)
        if index is not None:
            rates[index] += 1.0
    rates /= token_count
    initial = vector[len(_RHYTHM_NAMES) + len(_FUNCTION_WORDS) :]
    openings = []
    for sentence in sentence_list:
        sentence_words = words(sentence)
        if sentence_words:
            openings.append(sentence_words[0])
    opening_count = max(len(openings), 1)
    for index, word in enumerate(_INITIAL_WORDS):
        initial[index] = sum(opening == word for opening in openings) / opening_count
    return vector


def cliche_rate(text: str) -> float:
    """Fraction of tokens on a fixed AI-cliché list. Diagnostic only, not a feature."""
    tokens = words(text)
    if not tokens:
        return 0.0
    banned = set(_CLICHES)
    return sum(token in banned for token in tokens) / len(tokens)


def correctness(text: str, notes: dict) -> dict[str, float | bool | None]:
    """Numbers and claims against the notes.

    ``number_precision`` is 1 when every number in the paragraph is in the notes,
    so a value below 1 means the paragraph added a number.
    """
    scores = content_scores(text, notes)
    precision = scores["number_precision"]
    extra = None if precision is None else precision < 1.0 - 1e-9
    return {
        "number_recall": scores["number_recall"],
        "number_precision": precision,
        "has_extra_number": extra,
        "claim_coverage": claim_coverage(text, notes),
    }


def number_f1(text: str, notes: dict) -> float | None:
    """Harmonic mean of number recall and precision. ``None`` when either side is empty."""
    scores = content_scores(text, notes)
    recall = scores["number_recall"]
    precision = scores["number_precision"]
    if recall is None or precision is None or recall + precision == 0:
        return None
    return 2 * recall * precision / (recall + precision)


def claim_coverage(text: str, notes: dict) -> float | None:
    """Mean fraction of a claim's content words that appear in the paragraph."""
    raw = notes.get("core_claims") or []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    present = set(words(text))
    closed = set(_FUNCTION_WORDS)
    covered: list[float] = []
    for claim in raw:
        content = [token for token in words(str(claim)) if len(token) >= 5 and token not in closed]
        if content:
            covered.append(sum(token in present for token in content) / len(content))
    if not covered:
        return None
    return float(sum(covered) / len(covered))


def fit_logistic(features: np.ndarray, labels: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """L2-regularized logistic regression. Returns weights, bias, train mean, and train scale."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    scaled = (features - mean) / scale
    weights, bias = _newton(scaled, labels.astype(np.float64), l2)
    return weights, bias, mean, scale


def predict_proba(features: np.ndarray, weights: np.ndarray, bias: float, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Probability that a paragraph is human-styled, under the fitted direction."""
    scaled = (features - mean) / scale
    logits = np.clip(scaled @ weights + bias, -30, 30)
    return 1.0 / (1.0 + np.exp(-logits))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve. Labels are 1 for human and 0 for slop. Higher scores mean human."""
    positives = float(np.sum(labels == 1))
    negatives = float(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC needs both classes.")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and scores[order[stop]] == scores[order[start]]:
            stop += 1
        average = 0.5 * (start + 1 + stop)
        ranks[order[start:stop]] = average
        start = stop
    positive_ranks = ranks[labels == 1].sum()
    return float((positive_ranks - positives * (positives + 1) / 2) / (positives * negatives))


def _newton(features: np.ndarray, labels: np.ndarray, l2: float, iterations: int = 25) -> tuple[np.ndarray, float]:
    count, width = features.shape
    augmented = np.concatenate([features, np.ones((count, 1))], axis=1)
    weights = np.zeros(width + 1, dtype=np.float64)
    penalty = np.eye(width + 1)
    penalty[-1, -1] = 0.0
    for _ in range(iterations):
        logits = np.clip(augmented @ weights, -30, 30)
        probability = 1.0 / (1.0 + np.exp(-logits))
        gradient = augmented.T @ (probability - labels) / count + l2 * (penalty @ weights)
        variance = probability * (1.0 - probability)
        hessian = (augmented.T * variance) @ augmented / count + l2 * penalty
        hessian.flat[:: width + 2] += 1e-6
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return weights[:-1], float(weights[-1])
