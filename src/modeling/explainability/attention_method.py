"""Project the final-layer CLS attention onto the original token sequence."""

import numpy as np

from ..transformer_inference import attention_for_text
from .samples import Example


def last_layer_average(details: dict) -> np.ndarray:
    return details["layers"][-1].mean(axis=0)


def original_token_spans(tokens: list[str]) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for token in tokens:
        end = start + len(token)
        spans.append((start, end))
        start = end + 1
    return spans


def project_cls_attention(tokens: list[str], details: dict) -> np.ndarray:
    weights = last_layer_average(details)[0]
    spans = original_token_spans(tokens)
    scores = np.zeros(len(tokens), dtype=float)

    for weight, (start, end), special in zip(
        weights, details["offsets"], details["special_tokens"], strict=True
    ):
        if special or start == end:
            continue
        for index, (left, right) in enumerate(spans):
            if left <= start < end <= right:
                scores[index] += weight
                break
        else:
            raise ValueError(f"Subword offsets {start}:{end} do not match an original token.")

    total = scores.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("There is no finite attention mass on the original tokens.")
    return scores / total


def explain_attention(post: Example, model, tokenizer) -> dict:
    details = attention_for_text(model, tokenizer, post.text)
    if details["tokens"][0] != tokenizer.cls_token:
        raise ValueError("Expected the CLS token at the start of the attention matrix.")
    return {"scores": project_cls_attention(post.tokens, details).tolist()}
