"""Choose majority labels and handle missing or malformed human highlights."""

import pandas as pd

from .stage_02_data_quality import valid_rationale, vote_summary


def prepare_labels(posts: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    votes = posts["annotators"].map(vote_summary)
    has_majority = votes.map(lambda vote: vote[1] >= 2)
    exclusions = [
        {"post_id": post_id, "official_split": None, "reason": "no_majority"}
        for post_id in posts.loc[~has_majority, "post_id"]
    ]

    labeled = posts.loc[has_majority].copy()
    labeled["label"] = votes.loc[has_majority].map(lambda vote: vote[0])
    labeled["rationales"] = [
        [mask for mask in post.rationales if valid_rationale(mask, len(post.post_tokens))]
        for post in labeled.itertuples()
    ]
    labeled["rationale_available"] = labeled["rationales"].map(
        lambda masks: any(any(mask) for mask in masks)
    )

    return labeled, exclusions
