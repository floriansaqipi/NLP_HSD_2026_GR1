"""Read the published HateXplain posts and split assignments."""

from pathlib import Path

import pandas as pd


def load_corpus(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    # The outer JSON keys are post IDs, so each key becomes one DataFrame row.
    posts = pd.read_json(raw_dir / "dataset.json", orient="index", dtype=False)
    splits = pd.read_json(
        raw_dir / "post_id_divisions.json", typ="series", dtype=False
    ).to_dict()
    return posts, splits
