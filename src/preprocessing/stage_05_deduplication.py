"""Remove repeated text from lower-priority splits and clean training copies."""

import pandas as pd

SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def record_exclusions(rows: pd.DataFrame, reason: str) -> list[dict]:
    return rows[["post_id", "official_split"]].assign(reason=reason).to_dict("records")


def deduplicate_posts(posts: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    duplicates = posts.loc[posts["text_normalized"].duplicated(keep=False)]
    exclusions = []
    for _, group in duplicates.groupby("text_normalized", sort=False):
        priority = group["official_split"].map(SPLIT_PRIORITY)
        keep_priority = priority.eq(priority.max())
        exclusions.extend(
            record_exclusions(group.loc[~keep_priority], "duplicate_across_splits")
        )

        highest_priority = group.loc[keep_priority]
        if highest_priority["official_split"].iloc[0] != "train":
            continue

        if highest_priority["label"].nunique() > 1:
            exclusions.extend(
                record_exclusions(highest_priority, "conflicting_training_labels")
            )
        else:
            exclusions.extend(
                record_exclusions(highest_priority.iloc[1:], "repeated_training_text")
            )

    excluded_ids = {entry["post_id"] for entry in exclusions}
    kept = posts.loc[~posts["post_id"].isin(excluded_ids)].copy()
    kept["split"] = kept["official_split"]
    return kept, exclusions
