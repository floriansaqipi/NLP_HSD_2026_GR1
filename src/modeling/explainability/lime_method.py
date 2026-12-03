"""Fit a LIME explanation over the original token positions."""

from lime.lime_text import LimeTextExplainer

from ..data import LABELS
from .samples import SEED, Example

LIME_SAMPLES = 256


def explain_lime(post: Example, predict, mask_token: str) -> dict:
    explainer = LimeTextExplainer(
        class_names=list(LABELS),
        split_expression=lambda _: post.tokens,
        bow=False,
        mask_string=mask_token,
        feature_selection="none",
        random_state=SEED,
    )
    result = explainer.explain_instance(
        post.text, predict, labels=(post.target_index,),
        num_features=len(post.tokens), num_samples=LIME_SAMPLES,
    )
    by_position = dict(result.as_map()[post.target_index])
    if set(by_position) != set(range(len(post.tokens))):
        raise ValueError(f"LIME positions do not align with post {post.post_id}.")
    return {"scores": [float(by_position[position]) for position in range(len(post.tokens))]}
