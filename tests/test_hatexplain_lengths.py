import unittest

import pandas as pd

from src.preprocessing.stage_06_outlier_flagging import flag_length_outliers


class LengthTests(unittest.TestCase):
    def test_training_fences_flag_held_out_lengths_without_removing_rows(self):
        posts = pd.DataFrame(
            {
                "token_count": [2, 4, 6, 8, 10, 14, 99],
                "split": ["train"] * 5 + ["val", "test"],
            }
        )

        handoff = flag_length_outliers(posts)

        self.assertEqual(handoff["token_count"].tolist(), posts["token_count"].tolist())
        self.assertEqual(handoff["length_outlier"].tolist(), [False] * 6 + [True])
