import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.modeling.final_protocol import check_validation_predictions


class ProtocolTests(unittest.TestCase):
    def test_saved_validation_ids_labels_and_probabilities_are_checked(self):
        validation = pd.DataFrame({"post_id": ["val"], "label": ["normal"]})
        rows = {
            "model": "distilbert", "post_id": "val", "true_label": "normal",
            "predicted_label": "normal", "probabilities": [0.1, 0.8, 0.1],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(rows) + "\n", encoding="utf-8")
            check_validation_predictions(
                path, "distilbert", validation, np.array([[0.1, 0.8, 0.1]])
            )
            with self.assertRaises(AssertionError):
                check_validation_predictions(
                    path, "distilbert", validation, np.array([[0.2, 0.7, 0.1]])
                )
            with self.assertRaisesRegex(ValueError, "IDs or labels"):
                check_validation_predictions(
                    path, "distilbert", validation.assign(post_id="other"),
                    np.array([[0.1, 0.8, 0.1]]),
                )
