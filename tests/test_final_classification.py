import unittest

import numpy as np
import pandas as pd

from src.modeling.final_classification import (
    hate_offensive_swaps, official_test_rows, paired_correctness, prediction_rows,
)


class FinalClassificationTests(unittest.TestCase):
    def test_official_ids_have_to_match_exactly(self):
        posts = pd.DataFrame({
            "post_id": ["a", "b", "c"],
            "label": ["normal", "offensive", "hatespeech"],
            "text": ["first", "second", "third"],
            "split": ["test", "val", "test"],
        })
        test = official_test_rows(posts, ["c", "a"])
        self.assertEqual(test["post_id"].tolist(), ["a", "c"])
        with self.assertRaisesRegex(ValueError, "official test split"):
            official_test_rows(posts, ["b", "c"])

    def test_prediction_columns_and_probability_sum(self):
        test = pd.DataFrame({"post_id": ["a"], "label": ["hatespeech"]})
        rows = prediction_rows("model", test, np.array([[0.2, 0.1, 0.7]]))
        self.assertEqual(rows[0]["predicted_label"], "offensive")
        with self.assertRaisesRegex(ValueError, "invalid class probabilities"):
            prediction_rows("model", test, np.array([[0.2, 0.1, 0.8]]))

    def test_paired_outcomes_and_confusion_directions(self):
        counts = paired_correctness(
            ["normal"] * 4,
            ["normal", "normal", "offensive", "offensive"],
            ["normal", "offensive", "normal", "offensive"],
        )
        self.assertEqual(counts, {"both": 1, "baseline_only": 1, "distilbert_only": 1, "neither": 1})
        self.assertEqual(
            hate_offensive_swaps([[10, 2, 3], [4, 11, 5], [6, 7, 12]]),
            {"hatespeech_as_offensive": 3, "offensive_as_hatespeech": 6, "total": 9},
        )
