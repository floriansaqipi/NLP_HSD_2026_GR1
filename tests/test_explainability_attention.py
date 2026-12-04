import unittest

import numpy as np

from src.modeling.explainability.attention_method import project_cls_attention


class AttentionTests(unittest.TestCase):
    def test_subword_attention_sums_by_position_and_excludes_special_tokens(self):
        last_layer = np.zeros((2, 5, 5))
        last_layer[0, 0] = [0.2, 0.2, 0.2, 0.1, 0.3]
        last_layer[1, 0] = [0.1, 0.2, 0.4, 0.1, 0.2]
        details = {
            "layers": [np.zeros_like(last_layer), last_layer],
            "offsets": [[0, 0], [0, 2], [2, 4], [5, 9], [0, 0]],
            "special_tokens": [1, 0, 0, 0, 1],
        }

        scores = project_cls_attention(["word", "word"], details)

        np.testing.assert_allclose(scores, [5 / 6, 1 / 6])
