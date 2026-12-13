"""Flag unusual post lengths using the cleaned training split."""

import pandas as pd


def flag_length_outliers(posts: pd.DataFrame) -> pd.DataFrame:
    training_lengths = posts.loc[posts["split"].eq("train"), "token_count"]
    if training_lengths.empty:
        raise ValueError("At least one training post is needed to profile lengths.")

    q1, q3 = training_lengths.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    return posts.assign(
        length_outlier=~posts["token_count"].between(lower_fence, upper_fence)
    )
