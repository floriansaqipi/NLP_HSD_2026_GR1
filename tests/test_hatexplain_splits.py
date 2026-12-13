import unittest

import pandas as pd

from src.preprocessing.stage_05_deduplication import deduplicate_posts


def row(post_id, text, split, label="normal"):
    return {
        "post_id": post_id,
        "text_normalized": text,
        "official_split": split,
        "label": label,
    }


class SplitTests(unittest.TestCase):
    def test_test_then_validation_win_without_removing_test_copies(self):
        posts = pd.DataFrame(
            [
                row("train1", "shared", "train", "hatespeech"),
                row("val1", "shared", "val"),
                row("test1", "shared", "test"),
                row("test2", "shared", "test"),
                row("train2", "other", "train"),
                row("val2", "other", "val"),
            ]
        )

        kept, exclusions = deduplicate_posts(posts)

        self.assertEqual(kept["post_id"].tolist(), ["test1", "test2", "val2"])
        self.assertEqual(kept["split"].tolist(), ["test", "test", "val"])
        self.assertEqual(
            {entry["post_id"]: entry["reason"] for entry in exclusions},
            dict.fromkeys(["train1", "val1", "train2"], "duplicate_across_splits"),
        )

    def test_training_keeps_first_match_and_drops_conflicting_group(self):
        posts = pd.DataFrame(
            [
                row("second_id_first", "same label", "train"),
                row("first_id_second", "same label", "train"),
                row("conflict1", "disagreement", "train"),
                row("conflict2", "disagreement", "train", "offensive"),
            ]
        )

        kept, exclusions = deduplicate_posts(posts)

        self.assertEqual(kept["post_id"].tolist(), ["second_id_first"])
        self.assertEqual(
            {entry["post_id"]: entry["reason"] for entry in exclusions},
            {
                "first_id_second": "repeated_training_text",
                "conflict1": "conflicting_training_labels",
                "conflict2": "conflicting_training_labels",
            },
        )
