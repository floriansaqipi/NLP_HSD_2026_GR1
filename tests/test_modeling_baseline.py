from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np

from src.modeling.baseline import (
    BIGRAM_MODEL,
    UNIGRAM_MODEL,
    make_tfidf_model,
    predict_probabilities,
    save_verified_model,
    select_baseline,
)
from src.modeling.data import LABELS


TRAIN_TEXTS = [
    "repeat hate !", "repeat hate !",
    "some normal notes", "some normal notes",
    "repeated rude terms", "repeated rude terms",
]
TRAIN_LABELS = ["hatespeech"] * 2 + ["normal"] * 2 + ["offensive"] * 2


class BaselineTests(unittest.TestCase):
    def test_validation_vocabulary_stays_out_of_training(self):
        model = make_tfidf_model().fit(TRAIN_TEXTS, TRAIN_LABELS)
        probabilities = predict_probabilities(model, ["only_in_validation hate"])

        vocabulary = model.named_steps["tfidf"].vocabulary_
        self.assertNotIn("only_in_validation", vocabulary)
        self.assertIn("!", vocabulary)
        self.assertEqual(tuple(model.classes_), LABELS)
        self.assertEqual(probabilities.shape, (1, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0])

    def test_probability_columns_follow_the_documented_order(self):
        class ReorderedClassifier:
            classes_ = ["normal", "offensive", "hatespeech"]

            def predict_proba(self, texts):
                return np.array([[0.2, 0.3, 0.5]])

        probabilities = predict_probabilities(ReorderedClassifier(), ["some text"])

        np.testing.assert_allclose(probabilities, [[0.5, 0.2, 0.3]])

    def test_bigram_candidate_keeps_the_same_tokens_and_adds_phrases(self):
        unigrams = make_tfidf_model().fit(TRAIN_TEXTS, TRAIN_LABELS)
        bigrams = make_tfidf_model((1, 2)).fit(TRAIN_TEXTS, TRAIN_LABELS)
        unigram_vocab = unigrams.named_steps["tfidf"].vocabulary_
        bigram_vocab = bigrams.named_steps["tfidf"].vocabulary_

        self.assertTrue(unigram_vocab.keys() <= bigram_vocab.keys())
        self.assertNotIn("repeat hate", unigram_vocab)
        self.assertIn("repeat hate", bigram_vocab)

    def test_selection_uses_macro_f1_and_prefers_unigrams_on_a_tie(self):
        scores = {
            "majority": {"macro_f1": 1.0},
            UNIGRAM_MODEL: {"macro_f1": 0.6},
            BIGRAM_MODEL: {"macro_f1": 0.6},
        }

        self.assertEqual(select_baseline(scores), UNIGRAM_MODEL)
        scores[BIGRAM_MODEL]["macro_f1"] = 0.61
        self.assertEqual(select_baseline(scores), BIGRAM_MODEL)

    def test_saved_pipeline_reproduces_the_original_probabilities(self):
        model = make_tfidf_model().fit(TRAIN_TEXTS, TRAIN_LABELS)
        texts = ["repeat hate", "some notes", "terms unseen"]
        expected = predict_probabilities(model, texts)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.joblib"
            save_verified_model(path, model, texts)
            reloaded = joblib.load(path)

        np.testing.assert_array_equal(predict_probabilities(reloaded, texts), expected)
