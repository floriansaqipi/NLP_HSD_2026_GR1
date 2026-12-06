"""Select fixed explanation samples and keep their original token positions."""

from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

from ..data import LABELS

SEED = 42
SAMPLE_GROUPS = (
    ("correct_hatespeech", "hatespeech", "hatespeech", 10),
    ("correct_offensive", "offensive", "offensive", 10),
    ("correct_normal", "normal", "normal", 6),
    ("hatespeech_as_offensive", "hatespeech", "offensive", 2),
    ("offensive_as_hatespeech", "offensive", "hatespeech", 2),
)


@dataclass(frozen=True)
class Example:
    post_id: str
    group: str
    tokens: list[str]
    true_label: str | None
    predicted_label: str
    probabilities: list[float]
    human_positions: list[int]

    @property
    def text(self) -> str:
        return " ".join(self.tokens)

    @property
    def target_index(self) -> int:
        return LABELS.index(self.predicted_label)

    @property
    def has_human_reference(self) -> bool:
        return (
            self.true_label in ("hatespeech", "offensive")
            and self.true_label == self.predicted_label
            and bool(self.human_positions)
        )


def human_highlights(masks: list[list[int]], token_count: int) -> list[int]:
    if any(len(mask) != token_count or set(mask) - {0, 1} for mask in masks):
        raise ValueError("Human rationale masks must align with the original tokens.")
    return [
        position for position, votes in enumerate(zip(*masks))
        if 2 * sum(votes) >= len(masks)
    ]


def select_examples(
    dataset: Path,
    predictions: Path,
    *,
    split: str = "val",
    model: str | None = None,
    eligible_ids: set[str] | None = None,
) -> list[Example]:
    with dataset.open(encoding="utf-8") as file:
        posts = {
            row["post_id"]: row for row in map(json.loads, file)
            if row["split"] == split
        }
    with predictions.open(encoding="utf-8") as file:
        scores = [row for row in map(json.loads, file) if model is None or row["model"] == model]
    split_name = "validation" if split == "val" else split
    if len(scores) != len(posts) or {row["post_id"] for row in scores} != posts.keys():
        raise ValueError(f"The predictions must contain each {split_name} post exactly once.")

    highlights = {}
    for row in scores:
        post = posts[row["post_id"]]
        if (
            row["true_label"] != post["label"]
            or row["predicted_label"] not in LABELS
            or len(row["probabilities"]) != len(LABELS)
        ):
            raise ValueError(f"Invalid saved {split_name} prediction for {row['post_id']}.")
        if post["text"] != " ".join(post["post_tokens"]):
            raise ValueError(f"Original tokens do not reconstruct post {row['post_id']}.")
        highlights[row["post_id"]] = human_highlights(
            post["rationales"], len(post["post_tokens"])
        )

    if eligible_ids is not None:
        scores = [row for row in scores if row["post_id"] in eligible_ids]
    rng = Random(SEED)
    examples = []
    for group, actual, predicted, count in SAMPLE_GROUPS:
        needs_reference = actual == predicted and actual != "normal"
        pool = sorted(
            (
                row for row in scores
                if row["true_label"] == actual and row["predicted_label"] == predicted
                and (not needs_reference or highlights[row["post_id"]])
            ),
            key=lambda row: row["post_id"],
        )
        for row in rng.sample(pool, min(count, len(pool))):
            post_id = row["post_id"]
            examples.append(
                Example(
                    post_id, group, posts[post_id]["post_tokens"],
                    actual, predicted, row["probabilities"], highlights[post_id],
                )
            )
    return examples
