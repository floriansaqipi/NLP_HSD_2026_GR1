"""Validate post data and match it to the official splits."""

from collections import Counter

import pandas as pd

LABELS = {"hatespeech", "offensive", "normal"}
SPLITS = ("train", "val", "test")


def vote_summary(annotators: list[dict]) -> tuple[str, int]:
    votes = Counter(annotator["label"] for annotator in annotators)
    return votes.most_common(1)[0]


def valid_rationale(mask: list[int], token_count: int) -> bool:
    return (
        isinstance(mask, list)
        and len(mask) == token_count
        and all(type(value) is int and value in (0, 1) for value in mask)
    )


def split_lookup(splits: dict[str, list[str]], post_ids: pd.Index) -> dict[str, str]:
    if set(splits) != set(SPLITS):
        raise ValueError("Expected official train, val, and test splits.")

    lookup = {}
    for split, ids in splits.items():
        if not isinstance(ids, list):
            raise ValueError(f"Expected a list of post IDs for split {split}.")
        for post_id in ids:
            if not isinstance(post_id, str) or post_id not in post_ids:
                raise ValueError(f"Unknown post ID in split {split}: {post_id!r}")
            if post_id in lookup:
                raise ValueError(f"Duplicate official split assignment for {post_id}.")
            lookup[post_id] = split
    return lookup


def platform_from_id(post_id: str) -> str:
    if post_id.endswith("_gab"):
        return "gab"
    if post_id.endswith("_twitter"):
        return "twitter"
    return "unknown"


def validate_post(post: tuple) -> None:
    if not isinstance(post.Index, str) or not post.Index or post.post_id != post.Index:
        raise ValueError(f"Invalid or mismatched post ID: {post.Index!r}")
    tokens = post.post_tokens
    if not isinstance(tokens, list) or not tokens or any(
        not isinstance(token, str) or not token.strip() for token in tokens
    ):
        raise ValueError(f"Expected nonempty string tokens in {post.post_id}.")
    if not isinstance(post.annotators, list) or len(post.annotators) != 3:
        raise ValueError(f"Expected three annotator votes in {post.post_id}.")
    for annotator in post.annotators:
        if (
            not isinstance(annotator, dict)
            or annotator.get("label") not in LABELS
            or not isinstance(annotator.get("annotator_id"), int)
            or not isinstance(annotator.get("target"), list)
            or not all(isinstance(target, str) for target in annotator["target"])
        ):
            raise ValueError(f"Invalid annotator record in {post.post_id}.")
    if not isinstance(post.rationales, list):
        raise ValueError(f"Expected a rationale list in {post.post_id}.")


def validate_corpus(
    posts: pd.DataFrame, splits: dict[str, list[str]]
) -> pd.DataFrame:
    required_fields = {"post_id", "post_tokens", "annotators", "rationales"}
    if not required_fields <= set(posts.columns) or not posts.index.is_unique:
        raise ValueError("Expected all corpus fields and unique post IDs.")
    split_by_id = split_lookup(splits, posts.index)

    agreements = []
    rationale_statuses = []
    for post in posts.itertuples():
        validate_post(post)
        _, agreement = vote_summary(post.annotators)
        if (agreement >= 2) != (post.post_id in split_by_id):
            raise ValueError(f"Majority vote and split disagree for {post.post_id}.")
        agreements.append(agreement)

        has_invalid_mask = any(
            not valid_rationale(mask, len(post.post_tokens)) for mask in post.rationales
        )
        if has_invalid_mask:
            rationale_statuses.append("invalid")
        elif not post.rationales:
            rationale_statuses.append("missing")
        elif any(any(mask) for mask in post.rationales):
            rationale_statuses.append("highlighted")
        else:
            rationale_statuses.append("empty")

    return posts.assign(
        official_split=posts["post_id"].map(split_by_id),
        platform=posts["post_id"].map(platform_from_id),
        vote_agreement=agreements,
        rationale_status=rationale_statuses,
    )
