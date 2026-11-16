"""Load the training and validation rows from the HateXplain handoff."""

from pathlib import Path

import pandas as pd

LABELS = ("hatespeech", "normal", "offensive")
MODEL_COLUMNS = ["post_id", "label", "text"]


def load_modeling_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    posts = pd.read_json(path, lines=True, dtype=False)
    required = {*MODEL_COLUMNS, "split"}
    if not required.issubset(posts.columns):
        missing = ", ".join(sorted(required - set(posts.columns)))
        raise ValueError(f"Modeling data is missing columns: {missing}.")

    post_ids = posts["post_id"]
    if not post_ids.is_unique or not post_ids.map(is_nonempty_text).all():
        raise ValueError("Expected unique, nonempty post IDs.")
    if not posts["split"].isin(("train", "val", "test")).all():
        raise ValueError("Expected train, val, or test as the split.")

    train = posts.loc[posts["split"].eq("train"), MODEL_COLUMNS].copy()
    validation = posts.loc[posts["split"].eq("val"), MODEL_COLUMNS].copy()
    for name, split in (("Training", train), ("Validation", validation)):
        if split.empty:
            raise ValueError(f"{name} split is empty.")
        if not split["label"].isin(LABELS).all():
            raise ValueError(f"{name} split has an unknown label.")
        if not split["text"].map(is_nonempty_text).all():
            raise ValueError(f"{name} split has empty or invalid text.")
    if set(train["label"]) != set(LABELS):
        raise ValueError("The training split must contain all three labels.")

    return train, validation


def is_nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())
