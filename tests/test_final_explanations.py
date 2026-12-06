import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.modeling.explainability.evaluation import average_scores
from src.modeling.explainability.report import summarize
from src.modeling.explainability.samples import SAMPLE_GROUPS, select_examples


class FinalExplanationTests(unittest.TestCase):
    def test_sample_uses_eligible_test_ids_and_caps_small_groups(self):
        cases = [
            ("offensive", "offensive", "test", [[1, 0]]),
            ("offensive", "offensive", "test", [[0, 1]]),
            ("hatespeech", "hatespeech", "test", []),
            ("normal", "normal", "val", []),
        ]
        posts, predictions = [], []
        for index, (actual, predicted, split, rationales) in enumerate(cases):
            post_id = str(index)
            posts.append({
                "post_id": post_id, "split": split, "label": actual,
                "post_tokens": ["some", "text"], "text": "some text", "rationales": rationales,
            })
            if split == "test":
                predictions.append({
                    "model": "distilbert", "post_id": post_id, "true_label": actual,
                    "predicted_label": predicted, "probabilities": [0.3, 0.3, 0.4],
                })
        predictions.append({**predictions[0], "model": "tfidf_unigrams"})

        with TemporaryDirectory() as directory:
            dataset, scored = (Path(directory) / name for name in ("posts.jsonl", "scores.jsonl"))
            for path, rows in ((dataset, posts), (scored, predictions)):
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            options = {"split": "test", "model": "distilbert", "eligible_ids": {"0", "2"}}
            examples = select_examples(dataset, scored, **options)
            self.assertEqual(examples, select_examples(dataset, scored, **options))
        self.assertEqual([post.post_id for post in examples], ["0"])
        self.assertEqual(examples[0].group, "correct_offensive")
        self.assertEqual(examples[0].human_positions, [0])

    def test_zero_eligible_posts_have_no_scores_or_figure_links(self):
        metrics = {
            "split": "test", "sample_posts": 0, "mask_token": "[MASK]",
            "methods": average_scores([]),
            "sample_groups": [
                {"group": group, "quota": quota, "sampled": 0}
                for group, _, _, quota in SAMPLE_GROUPS
            ],
        }
        report = summarize(metrics)
        self.assertIn("0 test posts", report)
        self.assertIn("Correct hate-speech prediction | 0 | 10", report)
        self.assertNotIn(".png", report)
        self.assertIsNone(metrics["methods"]["shap"]["mean_probability_drop"])
