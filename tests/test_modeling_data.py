import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.modeling.data import LABELS, load_modeling_data
from src.modeling.metrics import score_predictions


def example_rows():
    return [
        {"post_id": "h", "text": "first training post", "label": LABELS[0], "split": "train"},
        {"post_id": "n", "text": "second training post", "label": LABELS[1], "split": "train"},
        {"post_id": "o", "text": "third training post", "label": LABELS[2], "split": "train"},
        {"post_id": "v", "text": "validation post", "label": LABELS[1], "split": "val"},
        {"post_id": "t", "text": "held-out post", "label": LABELS[1], "split": "test"},
    ]


class ModelingDataTests(unittest.TestCase):
    def read_rows(self, rows):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "posts.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            return load_modeling_data(path)

    def test_model_receives_only_training_and_validation(self):
        train, validation = self.read_rows(example_rows())

        self.assertEqual(train["post_id"].tolist(), ["h", "n", "o"])
        self.assertEqual(validation["post_id"].tolist(), ["v"])
        self.assertEqual(train.columns.tolist(), ["post_id", "label", "text"])

    def test_duplicate_id_is_rejected_even_across_splits(self):
        rows = example_rows()
        rows[-1]["post_id"] = "h"

        with self.assertRaisesRegex(ValueError, "unique"):
            self.read_rows(rows)

    def test_unknown_label_or_split_is_rejected(self):
        for column, message in (("label", "unknown label"), ("split", "as the split")):
            with self.subTest(column=column):
                rows = example_rows()
                rows[0][column] = "unknown"
                with self.assertRaisesRegex(ValueError, message):
                    self.read_rows(rows)

    def test_metrics_keep_hate_normal_offensive_order(self):
        scores = score_predictions(LABELS, ("offensive", "normal", "offensive"))

        self.assertEqual(scores["confusion_matrix"], [[0, 0, 1], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(scores["per_class"]["hatespeech"]["recall"], 0.0)
        self.assertEqual(scores["per_class"]["offensive"]["precision"], 0.5)
        self.assertAlmostEqual(scores["macro_f1"], 5 / 9)
