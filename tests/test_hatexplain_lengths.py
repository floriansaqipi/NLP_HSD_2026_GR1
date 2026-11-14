import unittest

import pandas as pd

from src.preprocessing.stage_06_handoff import prepare_handoff


class LengthTests(unittest.TestCase):
    def test_training_fences_flag_held_out_lengths_without_removing_rows(self):
        posts = pd.DataFrame(
            {
                "token_count": [2, 4, 6, 8, 10, 14, 99],
                "split": ["train"] * 5 + ["val", "test"],
                "label": ["normal"] * 7,
            }
        )

        handoff, report = prepare_handoff(posts)

        self.assertEqual(handoff["token_count"].tolist(), posts["token_count"].tolist())
        self.assertEqual(handoff["length_outlier"].tolist(), [False] * 6 + [True])
        self.assertIn("fences are -2 and 14 tokens", report)
