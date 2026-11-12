"""Remove repeated text from lower-priority splits and clean training copies."""

from collections import Counter

import pandas as pd

SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def record_exclusions(rows: pd.DataFrame, reason: str) -> list[dict]:
    return rows[["post_id", "official_split"]].assign(reason=reason).to_dict("records")


def clean_splits(posts: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], str]:
    duplicates = posts.loc[posts["text_normalized"].duplicated(keep=False)]
    exclusions = []
    overlap_groups = 0
    evaluation_duplicate_groups = 0
    for _, group in duplicates.groupby("text_normalized", sort=False):
        priority = group["official_split"].map(SPLIT_PRIORITY)
        keep_priority = priority.eq(priority.max())
        lower_priority = group.loc[~keep_priority]
        if not lower_priority.empty:
            overlap_groups += 1
            exclusions.extend(record_exclusions(lower_priority, "duplicate_across_splits"))

        highest_priority = group.loc[keep_priority]
        if highest_priority["official_split"].iloc[0] != "train":
            evaluation_duplicate_groups += int(len(highest_priority) > 1)
        elif highest_priority["label"].nunique() > 1:
            exclusions.extend(record_exclusions(highest_priority, "conflicting_training_labels"))
        else:
            exclusions.extend(record_exclusions(highest_priority.iloc[1:], "repeated_training_text"))

    excluded_ids = {entry["post_id"] for entry in exclusions}
    kept = posts.loc[~posts["post_id"].isin(excluded_ids)].copy()
    kept["split"] = kept["official_split"]

    removal_counts = Counter(entry["reason"] for entry in exclusions)
    report = "\n".join(
        [
            "## Duplicate handling",
            "",
            f"Found {overlap_groups:,} groups crossing official splits.",
            "Used test, then validation, then training to decide which split keeps the text.",
            f"Removed {removal_counts['duplicate_across_splits']:,} lower-priority rows.",
            f"Removed {removal_counts['repeated_training_text']:,} repeated training rows with matching labels.",
            f"Removed {removal_counts['conflicting_training_labels']:,} training rows with conflicting labels.",
            f"Kept {evaluation_duplicate_groups:,} duplicate groups within a single held-out split.",
            "",
            "```text",
            kept["split"].value_counts().to_string(),
            "```",
        ]
    )
    return kept, exclusions, report
