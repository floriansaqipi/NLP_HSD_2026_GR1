"""Prepare HateXplain text for the pinned DistilBERT model."""

from collections.abc import Sequence

from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from .data import LABELS

MODEL_NAME = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 128
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


def load_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("DistilBERT requires a fast tokenizer for text offsets.")
    return tokenizer


def token_lengths(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[int]:
    encoded = tokenizer(texts, return_length=True, truncation=False, verbose=False)
    return encoded["length"]


class TokenizedPosts(Dataset):
    """Store the encoded text and label for each post. Batches pad later."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerFast, texts: list[str], labels: Sequence[str]
    ) -> None:
        self.inputs = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
        self.labels = [LABEL_TO_ID[label] for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        item = {key: values[index] for key, values in self.inputs.items()}
        item["labels"] = self.labels[index]
        return item
