"""Flag unusual post lengths using the cleaned training split."""

import pandas as pd

from .stage_02_validate import SPLITS


def prepare_handoff(posts: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    training_lengths = posts.loc[posts["split"].eq("train"), "token_count"]
    if training_lengths.empty:
        raise ValueError("At least one training post is needed to profile lengths.")

    q1, q3 = training_lengths.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    handoff = posts.assign(
        length_outlier=~posts["token_count"].between(lower_fence, upper_fence)
    )

    by_split = handoff.groupby("split")
    lengths = by_split["token_count"].agg(
        minimum="min", median="median", maximum="max", skew="skew"
    )
    lengths["outliers"] = by_split["length_outlier"].sum()
    class_counts = pd.crosstab(handoff["split"], handoff["label"]).reindex(
        SPLITS, fill_value=0
    )

    report = "\n".join(
        [
            "## Model handoff",
            "",
            f"Training length quartiles are {q1:g} and {q3:g} tokens (IQR {iqr:g}).",
            f"The 1.5×IQR fences are {lower_fence:g} and {upper_fence:g} tokens.",
            f"Flagged and kept {handoff['length_outlier'].sum():,} unusual lengths.",
            "",
            "Token lengths by split",
            "",
            "```text",
            lengths.reindex(SPLITS).round(2).to_string(index_names=False),
            "```",
            "",
            "Class counts by split",
            "",
            "```text",
            class_counts.to_string(index_names=False),
            "```",
        ]
    )
    return handoff, report
