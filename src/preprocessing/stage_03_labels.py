"""Choose majority labels and keep only valid human highlights."""

import pandas as pd

from .stage_02_validate import valid_rationale, vote_summary


def prepare_labels(posts: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], str]:
    votes = posts["annotators"].map(vote_summary)
    has_majority = votes.map(lambda vote: vote[1] >= 2)
    exclusions = (
        posts.loc[~has_majority, ["post_id"]]
        .assign(official_split=None, reason="no_majority")
        .to_dict("records")
    )

    labeled = posts.loc[has_majority].copy()
    labeled["label"] = votes.loc[has_majority].map(lambda vote: vote[0])
    original_mask_count = labeled["rationales"].str.len().sum()
    labeled["rationales"] = [
        [mask for mask in post.rationales if valid_rationale(mask, len(post.post_tokens))]
        for post in labeled.itertuples()
    ]
    labeled["rationale_available"] = labeled["rationales"].map(
        lambda masks: any(any(mask) for mask in masks)
    )

    removed_masks = original_mask_count - labeled["rationales"].str.len().sum()
    report = "\n".join(
        [
            "## Labels and human highlights",
            "",
            f"Kept {len(labeled):,} posts with at least two matching votes.",
            f"Excluded {len(exclusions):,} posts with three different votes.",
            f"Removed malformed rationale masks ({removed_masks:,} total).",
            f"Kept {labeled['rationale_available'].sum():,} posts with a valid highlight.",
            "",
            "```text",
            labeled["label"].value_counts().to_string(),
            "```",
        ]
    )
    return labeled, exclusions, report
