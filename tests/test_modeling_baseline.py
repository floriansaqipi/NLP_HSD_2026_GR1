import unittest

import numpy as np

from src.modeling.baseline import make_tfidf_model, predict_probabilities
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
