import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.modeling.baseline import UNIGRAM_MODEL
from src.modeling.data import LABELS
from src.modeling.transformer_comparison import baseline_scores


class ComparisonTests(unittest.TestCase):
    def test_baseline_rows_must_match_the_validation_ids_and_labels(self):
        validation = pd.DataFrame({"post_id": ["val_1"], "label": ["normal"]})
        with TemporaryDirectory() as directory:
            path = Path(directory)
            metrics = {
                "selected_model": UNIGRAM_MODEL,
                "scored_split": "val",
                "label_order": LABELS,
                "models": {UNIGRAM_MODEL: {"macro_f1": 0.6}},
            }
            (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            row = {"model": UNIGRAM_MODEL, "post_id": "val_1", "true_label": "normal"}
            (path / "validation_predictions.jsonl").write_text(
                json.dumps(row) + "\n", encoding="utf-8"
            )

            self.assertEqual(baseline_scores(path, validation), {"macro_f1": 0.6})
            for post_id, label in (("wrong_id", "normal"), ("val_1", "offensive")):
                changed = validation.assign(post_id=post_id, label=label)
                with self.assertRaisesRegex(ValueError, "validation IDs or labels"):
                    baseline_scores(path, changed)
