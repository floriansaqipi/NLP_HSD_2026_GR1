import unittest

import numpy as np

from src.modeling.explainability.lime_method import explain_lime
from src.modeling.explainability.samples import Example


class LimeTests(unittest.TestCase):
    def test_lime_keeps_repeated_words_at_distinct_positions(self):
        post = Example(
            "repeat", "fixture", ["word", "and", "word"], "hatespeech", "hatespeech",
            [0.4, 0.3, 0.3], [0],
        )

        def predict(texts):
            scores = []
            for text in texts:
                first, _, last = text.split()
                hate = 0.1 + 0.2 * (first != "[MASK]") + 0.1 * (last != "[MASK]")
                scores.append([hate, (1 - hate) / 2, (1 - hate) / 2])
            return np.array(scores)

        weights = explain_lime(post, predict, "[MASK]")["scores"]

        self.assertEqual(len(weights), 3)
        self.assertGreater(weights[0], weights[2])
        self.assertGreater(weights[2], weights[1])
        self.assertEqual(explain_lime(post, predict, "[MASK]")["scores"], weights)
