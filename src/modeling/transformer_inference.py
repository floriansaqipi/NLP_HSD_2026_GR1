"""Load the exported DistilBERT checkpoint and score text batches."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import LABELS
from .transformer_data import MAX_LENGTH


def load_checkpoint(directory: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, use_safetensors=True, local_files_only=True
    )
    if model.config.id2label != dict(enumerate(LABELS)):
        raise ValueError("The checkpoint labels do not match the project label order.")
    return model.to(device).eval(), tokenizer


def predict_probabilities(model, tokenizer, texts: Sequence[str], batch_size: int = 4) -> np.ndarray:
    """Return one row of softmax scores per text in the shared label order."""
    texts = list(texts)
    if not texts:
        return np.empty((0, len(LABELS)), dtype=np.float32)

    scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(model.device)
            logits = model(**batch).logits.float()
            scores.append(logits.softmax(dim=-1).cpu().numpy())
    return np.concatenate(scores)
