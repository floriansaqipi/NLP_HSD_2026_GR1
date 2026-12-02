"""Explain a predicted class with permutation SHAP on original token positions."""

import numpy as np
import shap

from .masking import mask_text
from .samples import SEED, Example

PERMUTATION_PASSES = 5


def explain_shap(post: Example, predict, mask_token: str) -> dict:
    size = len(post.tokens)

    def score_visible_tokens(visible_masks):
        texts = [
            mask_text(post.tokens, np.flatnonzero(~mask.astype(bool)), mask_token)
            for mask in visible_masks
        ]
        return predict(texts)[:, post.target_index].astype(np.float64)

    background = np.zeros((1, size), dtype=bool)
    explainer = shap.PermutationExplainer(
        score_visible_tokens, shap.maskers.Independent(background), seed=SEED
    )
    result = explainer(
        np.ones((1, size), dtype=bool),
        max_evals=PERMUTATION_PASSES * (2 * size + 1),
        batch_size=16,
        silent=True,
    )
    scores = result.values[0]
    base = float(result.base_values[0])
    expected = post.probabilities[post.target_index]
    if not np.isclose(base + scores.sum(), expected, atol=1e-5, rtol=1e-5):
        raise ValueError(f"SHAP did not reconstruct the predicted score for {post.post_id}.")
    return {"scores": scores.tolist(), "all_masked_probability": base}
