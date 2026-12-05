import unittest

import numpy as np

from src.modeling.explainability.evaluation import evaluate_explanations, human_token_f1, top_positions
from src.modeling.explainability.samples import Example


class EvaluationTests(unittest.TestCase):
    def test_human_agreement_skips_wrong_predictions_and_empty_highlights(self):
        correct = Example("a", "fixture", ["one", "two"], "hatespeech", "hatespeech", [0.8, 0.1, 0.1], [1])
        wrong = Example("b", "fixture", ["one", "two"], "offensive", "hatespeech", [0.8, 0.1, 0.1], [1])
        normal = Example("c", "fixture", ["one", "two"], "normal", "normal", [0.1, 0.8, 0.1], [])

        self.assertEqual(top_positions([0.5, 0.5, -0.1], 2), [0, 1])
        self.assertEqual(human_token_f1(correct, [0.1, 0.9]), 1.0)
        self.assertIsNone(human_token_f1(wrong, [0.1, 0.9]))
        self.assertIsNone(human_token_f1(normal, [0.1, 0.9]))

    def test_methods_share_the_random_baseline_and_mask_the_same_number_of_tokens(self):
        post = Example(
            "a", "fixture", "a b c d e f".split(), "hatespeech", "hatespeech",
            [0.8, 0.1, 0.1], [0],
        )
        scores = {
            "shap": {"a": [6, 5, 4, 3, 2, 1]},
            "lime": {"a": [1, 2, 3, 4, 5, 6]},
            "attention": {"a": [1, 2, 3, 6, 5, 4]},
        }

        def predict(texts):
            self.assertEqual(len(texts), 14)
            self.assertEqual([text.count("[MASK]") for text in texts], [0] + [5] * 13)
            original_and_masked = np.array([0.8, 0.3, 0.4, 0.5] + [0.45] * 10)
            return np.column_stack((original_and_masked, (1 - original_and_masked) / 2, (1 - original_and_masked) / 2))

        results = evaluate_explanations([post], scores, predict, "[MASK]")

        self.assertEqual([row["masked_positions"] for row in results], [[0, 1, 2, 3, 4], [5, 4, 3, 2, 1], [3, 4, 5, 2, 1]])
        np.testing.assert_allclose([row["mean_random_drop"] for row in results], [0.35] * 3)
        np.testing.assert_allclose([row["drop_over_random"] for row in results], [0.15, 0.05, -0.05])
