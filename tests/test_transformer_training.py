import unittest

from src.modeling.transformer_training import best_epoch


class CheckpointSelectionTests(unittest.TestCase):
    def test_best_macro_f1_wins_and_earlier_epoch_wins_ties(self):
        first = {"epoch": 1, "macro_f1": 0.65}
        second = {"epoch": 2, "macro_f1": 0.65}

        self.assertEqual(best_epoch([first, second]), first)
        second["macro_f1"] = 0.68
        self.assertEqual(best_epoch([first, second]), second)
