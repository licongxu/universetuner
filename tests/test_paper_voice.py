"""The voice scores separate a faithful paragraph from an empty one."""

import unittest

import numpy as np

from benchmark.voice_metrics import (
    content_scores,
    extract_numbers,
    mauve_from_features,
    mauve_from_histograms,
    sentence_length_std,
    style_distance,
)
from benchmark.voice import score_texts
from benchmark.voice_style import auroc, correctness, fit_logistic, number_f1, predict_proba, style_vector


def _notes() -> dict:
    return {
        "facts_and_numbers": ["H0 = 71.6 ± 2.1 km s−1 Mpc−1.", "Errors: 95% CL."],
    }


class VoiceMetricTest(unittest.TestCase):
    def test_numbers_ignore_units_and_match_percents(self) -> None:
        found = extract_numbers("H0 = 71.6 ± 2.1 km s−1, at 95% CL.")
        self.assertEqual(found, {"71.6", "2.1", "95"})

    def test_human_paragraph_covers_the_notes(self) -> None:
        text = "We find H0 = 71.6 ± 2.1 at 95% CL."
        scores = content_scores(text, _notes())
        self.assertEqual(scores["number_recall"], 1.0)
        self.assertNotIn("citation_recall", scores)
        empty = content_scores("It is important to delve into this question.", _notes())
        self.assertEqual(empty["number_recall"], 0.0)

    def test_auroc_of_a_perfect_ranking_is_one(self) -> None:
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([0, 0, 1, 1])
        self.assertEqual(auroc(scores, labels), 1.0)

    def test_logistic_separates_a_shifted_feature(self) -> None:
        rng = np.random.default_rng(0)
        human = rng.normal(loc=2.0, scale=0.4, size=(40, 3))
        slop = rng.normal(loc=-2.0, scale=0.4, size=(40, 3))
        features = np.vstack([human, slop])
        labels = np.concatenate([np.ones(40), np.zeros(40)])
        weights, bias, mean, scale = fit_logistic(features, labels, l2=0.01)
        probability = predict_proba(features, weights, bias, mean, scale)
        self.assertGreater(auroc(probability, labels), 0.95)

    def test_style_vector_ignores_a_content_noun(self) -> None:
        short = style_vector("The flux is 1.2.")
        longer = style_vector("The flux is 1.2 in the galaxy cluster.")
        self.assertEqual(len(short), len(longer))

    def test_an_extra_number_is_flagged(self) -> None:
        scored = correctness("The value is 1.2 and also 99.", {"facts_and_numbers": ["1.2"], "core_claims": []})
        self.assertEqual(scored["number_recall"], 1.0)
        self.assertLess(scored["number_precision"], 1.0)
        self.assertTrue(scored["has_extra_number"])

    def test_later_output_is_scored_without_refitting(self) -> None:
        width = len(style_vector("The value is 1.2."))
        fitted = {
            "weights": np.zeros(width),
            "bias": 0.0,
            "mean": np.zeros(width),
            "scale": np.ones(width),
        }
        rows = [{"structured_notes": {"facts_and_numbers": ["1.2"], "core_claims": ["The measured flux is 1.2"]}}]
        result = score_texts(rows, ["The measured flux is 1.2 and 99."], fitted)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["extra_number_fraction"], 1.0)
        self.assertGreater(result["claim_coverage_mean"], 0.5)

    def test_number_f1_is_one_when_the_note_number_is_present(self) -> None:
        score = number_f1("The value is 1.2.", {"facts_and_numbers": ["1.2"]})
        self.assertEqual(score, 1.0)

    def test_varied_sentences_have_a_higher_length_std(self) -> None:
        varied = "Short. This sentence is much longer than the first one and keeps going."
        flat = "This sentence is medium length. This sentence is medium length."
        self.assertGreater(sentence_length_std(varied), sentence_length_std(flat))

    def test_same_paper_style_is_closer_than_a_flat_paragraph(self) -> None:
        references = [
            "The lensing signal is 1.2 sigma. The prior is flat.",
            "The residual is 0.4 sigma. The fit remains stable.",
        ]
        close = "The shear is 0.8 sigma. The posterior stays compact."
        flat = (
            "Furthermore it is important to delve into the broader implications of this "
            "comprehensive framework for future work in the field."
        )
        self.assertLess(style_distance(close, references), style_distance(flat, references))

    def test_identical_histograms_score_one(self) -> None:
        hist = np.array([0.25, 0.25, 0.5])
        self.assertEqual(mauve_from_histograms(hist, hist), 1.0)

    def test_a_shifted_cloud_scores_below_a_matched_cloud(self) -> None:
        rng = np.random.default_rng(0)
        human = rng.normal(loc=0.0, scale=0.3, size=(80, 8))
        matched = rng.normal(loc=0.0, scale=0.3, size=(80, 8))
        shifted = rng.normal(loc=4.0, scale=0.3, size=(80, 8))
        close = mauve_from_features(human, matched, seed=0, pca_dim=8)
        far = mauve_from_features(human, shifted, seed=0, pca_dim=8)
        self.assertGreater(close, far)
