import unittest

import pandas as pd

from src.preprocessing.stage_03_labels import prepare_labels


def post(post_id, labels, rationales, split="train"):
    return {
        "post_id": post_id,
        "official_split": split,
        "annotators": [{"label": label} for label in labels],
        "post_tokens": ["two", "tokens"],
        "rationales": rationales,
    }


class LabelTests(unittest.TestCase):
    def test_tie_is_logged_and_excluded(self):
        posts = pd.DataFrame(
            [
                post("tie", ["normal", "hatespeech", "offensive"], [], None),
                post("majority", ["normal", "normal", "offensive"], []),
            ]
        )

        labeled, exclusions, _ = prepare_labels(posts)

        self.assertEqual(labeled["label"].tolist(), ["normal"])
        self.assertEqual(exclusions, [
            {"post_id": "tie", "official_split": None, "reason": "no_majority"}
        ])

    def test_masks_are_checked_without_dropping_classification_rows(self):
        votes = ["hatespeech", "hatespeech", "hatespeech"]
        posts = pd.DataFrame(
            [
                post("bad_length", votes, [[1, 0, 0], [0, 1]]),
                post("bad_value", votes, [[2, 0]]),
                post("empty", votes, [[0, 0]]),
                post("missing", votes, []),
            ]
        )

        labeled, exclusions, _ = prepare_labels(posts)

        self.assertEqual(exclusions, [])
        self.assertEqual(labeled["rationales"].tolist(), [[[0, 1]], [], [[0, 0]], []])
        self.assertEqual(labeled["rationale_available"].tolist(), [True, False, False, False])
