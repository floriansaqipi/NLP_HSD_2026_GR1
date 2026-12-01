import unittest

from src.modeling.explainability.samples import Example, human_highlights


class SampleTests(unittest.TestCase):
    def test_human_highlights_use_half_the_valid_masks(self):
        self.assertEqual(human_highlights([[1, 0, 1], [1, 0, 0]], 3), [0, 2])
        self.assertEqual(human_highlights([[1, 0], [0, 0], [0, 1]], 2), [])
        with self.assertRaisesRegex(ValueError, "align"):
            human_highlights([[1, 0]], 3)

    def test_only_correct_predictions_with_highlights_have_human_reference(self):
        error = Example("a", "error", ["one"], "hatespeech", "offensive", [0.1, 0.2, 0.7], [0])
        normal = Example("b", "normal", ["one"], "normal", "normal", [0.1, 0.7, 0.2], [])
        correct = Example("c", "correct", ["one"], "hatespeech", "hatespeech", [0.7, 0.2, 0.1], [0])

        self.assertFalse(error.has_human_reference)
        self.assertFalse(normal.has_human_reference)
        self.assertTrue(correct.has_human_reference)
