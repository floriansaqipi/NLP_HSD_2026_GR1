from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

from src.modeling.data import LABELS
from src.modeling.transformer_inference import (
    attention_for_text,
    load_checkpoint,
    predict_probabilities,
)


class TransformerInferenceTests(unittest.TestCase):
    def test_checkpoint_probabilities_and_repeated_word_offsets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            vocabulary = path / "vocab.txt"
            vocabulary.write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nword\n", encoding="utf-8"
            )
            tokenizer = DistilBertTokenizerFast(vocab_file=str(vocabulary))
            config = DistilBertConfig(
                vocab_size=6, n_layers=2, n_heads=2, dim=16, hidden_dim=32,
                num_labels=3, id2label=dict(enumerate(LABELS)),
            )
            model = DistilBertForSequenceClassification(config).eval()
            texts = ["word word", "word"]
            original = predict_probabilities(model, tokenizer, texts, batch_size=1)
            model.save_pretrained(path, safe_serialization=True)
            tokenizer.save_pretrained(path)

            reloaded, tokenizer = load_checkpoint(
                path, torch.device("cpu"), eager_attention=True
            )
            scores = predict_probabilities(reloaded, tokenizer, texts, batch_size=1)
            explanation = attention_for_text(reloaded, tokenizer, texts[0])

        self.assertEqual(scores.shape, (2, 3))
        np.testing.assert_allclose(scores, original, atol=1e-6)
        np.testing.assert_allclose(scores.sum(axis=1), [1, 1], atol=1e-6)
        self.assertEqual(explanation["offsets"], [[0, 0], [0, 4], [5, 9], [0, 0]])
        self.assertEqual(len(explanation["layers"]), 2)
        self.assertEqual(explanation["layers"][0].shape, (2, 4, 4))
