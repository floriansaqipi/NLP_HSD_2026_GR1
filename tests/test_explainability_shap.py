import unittest

import numpy as np

from src.modeling.explainability.masking import mask_text
from src.modeling.explainability.samples import Example
from src.modeling.explainability.shap_method import explain_shap


def toy_predict(texts):
    scores = []
    for text in texts:
        first, _, last = text.split()
        hate = 0.1 + 0.2 * (first != "[MASK]") + 0.1 * (last != "[MASK]")
        scores.append([hate, (1 - hate) / 2, (1 - hate) / 2])
    return np.array(scores)


def toy_example():
    return Example("repeat", "fixture", ["word", "and", "word"], "hatespeech", "hatespeech", [0.4, 0.3, 0.3], [0])


class ShapTests(unittest.TestCase):
    def test_mask_keeps_repeated_words_at_distinct_positions(self):
        self.assertEqual(mask_text(["word", "and", "word"], [2], "[MASK]"), "word and [MASK]")

    def test_shap_adds_up_to_the_change_from_all_masked(self):
        result = explain_shap(toy_example(), toy_predict, "[MASK]")

        np.testing.assert_allclose(result["scores"], [0.2, 0.0, 0.1], atol=1e-12)
        self.assertAlmostEqual(result["all_masked_probability"], 0.1)
        self.assertAlmostEqual(sum(result["scores"]) + result["all_masked_probability"], 0.4)
