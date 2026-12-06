"""Measure human-token agreement and score changes after masking words."""

from random import Random
from statistics import mean

from .masking import mask_text
from .samples import SEED, Example

METHODS = ("shap", "lime", "attention")
TOKENS_TO_MASK = 5
RANDOM_MASKS = 10


def top_positions(scores: list[float], count: int) -> list[int]:
    return sorted(range(len(scores)), key=lambda position: (-scores[position], position))[:count]


def human_token_f1(post: Example, scores: list[float]) -> float | None:
    if not post.has_human_reference:
        return None
    human = set(post.human_positions)
    selected = set(top_positions(scores, len(human)))
    return 2 * len(human & selected) / (len(human) + len(selected))


def evaluate_explanations(
    examples: list[Example], scores_by_method: dict, predict, mask_token: str
) -> list[dict]:
    rng = Random(SEED)
    results = []
    for post in examples:
        count = min(TOKENS_TO_MASK, len(post.tokens))
        scored = {method: scores_by_method[method][post.post_id] for method in METHODS}
        selected = {method: top_positions(scored[method], count) for method in METHODS}
        random_positions = [
            rng.sample(range(len(post.tokens)), count) for _ in range(RANDOM_MASKS)
        ]
        masks = [*selected.values(), *random_positions]
        texts = [post.text] + [
            mask_text(post.tokens, positions, mask_token) for positions in masks
        ]
        original, *masked = predict(texts)[:, post.target_index].tolist()
        random_drop = original - mean(masked[len(METHODS):])

        for method, probability in zip(METHODS, masked[: len(METHODS)], strict=True):
            drop = original - probability
            results.append(
                {
                    "post_id": post.post_id,
                    "method": method,
                    "target_label": post.predicted_label,
                    "human_token_f1": human_token_f1(post, scored[method]),
                    "masked_positions": selected[method],
                    "original_probability": original,
                    "masked_probability": probability,
                    "probability_drop": drop,
                    "mean_random_drop": random_drop,
                    "drop_over_random": drop - random_drop,
                }
            )
    return results


def average_scores(results: list[dict]) -> dict:
    summary = {}
    for method in METHODS:
        rows = [row for row in results if row["method"] == method]
        f1_scores = [row["human_token_f1"] for row in rows if row["human_token_f1"] is not None]
        summary[method] = {
            "human_posts": len(f1_scores),
            "mean_human_token_f1": mean(f1_scores) if f1_scores else None,
            "masking_posts": len(rows),
            "mean_probability_drop": mean(row["probability_drop"] for row in rows) if rows else None,
            "mean_random_drop": mean(row["mean_random_drop"] for row in rows) if rows else None,
            "mean_drop_over_random": mean(row["drop_over_random"] for row in rows) if rows else None,
        }
    return summary
