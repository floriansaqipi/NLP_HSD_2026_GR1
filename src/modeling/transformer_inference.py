"""Load the exported DistilBERT checkpoint and score text batches."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import LABELS
from .transformer_data import MAX_LENGTH


def load_checkpoint(directory: Path, device: torch.device, *, eager_attention: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, local_files_only=True)
    options = {"attn_implementation": "eager"} if eager_attention else {}
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, use_safetensors=True, local_files_only=True, **options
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


def attention_for_text(model, tokenizer, text: str) -> dict:
    """Return one attention array per layer and offsets into the input string."""
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    special_tokens = encoded.pop("special_tokens_mask")[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())
    with torch.inference_mode():
        result = model(**encoded.to(model.device), output_attentions=True)
    if result.attentions is None:
        raise RuntimeError("Load the checkpoint with eager attention to obtain weights.")

    return {
        "tokens": tokens,
        "offsets": offsets,
        "special_tokens": special_tokens,
        "layers": [layer[0].float().cpu().numpy() for layer in result.attentions],
    }
