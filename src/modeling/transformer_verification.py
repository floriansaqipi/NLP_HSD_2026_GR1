"""Check the saved classifier against its reports and inspect attention."""

import json
from pathlib import Path

import numpy as np
import torch

from .data import LABELS, load_modeling_data
from .transformer_inference import attention_for_text, load_checkpoint, predict_probabilities


def verify_explanations(
    dataset: Path, model_dir: Path, report_dir: Path, device: torch.device, batch_size: int
) -> None:
    _, validation = load_modeling_data(dataset)
    metrics = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    if tuple(metrics["label_order"]) != LABELS:
        raise ValueError("The report's probability columns are in a different order.")
    with (report_dir / "validation_predictions.jsonl").open(encoding="utf-8") as file:
        reported = [json.loads(line) for line in file]
    reported_rows = [(row["post_id"], row["true_label"]) for row in reported]
    if reported_rows != list(zip(validation["post_id"], validation["label"], strict=True)):
        raise ValueError("The report's validation IDs or labels differ from the handoff.")

    model, tokenizer = load_checkpoint(model_dir, device)
    scores = predict_probabilities(model, tokenizer, validation["text"].tolist(), batch_size)
    expected = np.array([row["probabilities"] for row in reported])
    np.testing.assert_allclose(scores, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-6)
    print(f"Reloaded probabilities match all {len(validation):,} validation posts.")
    del model

    model, tokenizer = load_checkpoint(model_dir, device, eager_attention=True)
    post = validation.iloc[0]
    text = post["text"]
    details = attention_for_text(model, tokenizer, text)
    token_count = len(details["tokens"])
    shape = (model.config.n_heads, token_count, token_count)
    if len(details["layers"]) != model.config.n_layers:
        raise ValueError("Missing attention layers.")
    if len(details["offsets"]) != token_count:
        raise ValueError("Offsets do not match the attention tokens.")
    for matrix in details["layers"]:
        if matrix.shape != shape:
            raise ValueError("Attention dimensions do not match the tokens.")
        np.testing.assert_allclose(matrix.sum(axis=-1), 1.0, atol=1e-5)

    text_offsets = [
        (start, end)
        for (start, end), special in zip(
            details["offsets"], details["special_tokens"], strict=True
        )
        if not special
    ]
    if not text_offsets or not all(0 <= start < end <= len(text) for start, end in text_offsets):
        raise ValueError("The tokenizer returned invalid text offsets.")
    print(
        f"Validation post {post['post_id']} has {len(details['layers'])} attention layers, "
        f"{shape[0]} heads per layer, and {len(text_offsets)} subword offsets."
    )
