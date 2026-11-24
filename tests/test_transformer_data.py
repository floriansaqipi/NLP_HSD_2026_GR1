from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from transformers import BertTokenizerFast, DataCollatorWithPadding

from src.modeling.transformer_data import MAX_LENGTH, TokenizedPosts, token_lengths


class TokenizationTests(unittest.TestCase):
    def test_tokenization_truncates_and_pads_only_in_the_batch(self):
        with TemporaryDirectory() as directory:
            vocabulary = Path(directory) / "vocab.txt"
            vocabulary.write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nword\n", encoding="utf-8"
            )
            tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
            texts = ["word", " ".join(["word"] * 140)]

            lengths = token_lengths(tokenizer, texts)
            posts = TokenizedPosts(tokenizer, texts, ["hatespeech", "offensive"])
            batch = DataCollatorWithPadding(tokenizer)([posts[0], posts[1]])

        self.assertEqual(lengths, [3, 142])
        self.assertEqual(len(posts[0]["input_ids"]), 3)
        self.assertEqual(len(posts[1]["input_ids"]), MAX_LENGTH)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, MAX_LENGTH))
        self.assertEqual(batch["attention_mask"].sum(dim=1).tolist(), [3, MAX_LENGTH])
        self.assertEqual(batch["labels"].tolist(), [0, 2])
