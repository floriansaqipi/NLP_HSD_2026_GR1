"""Print the first ten posts from the local HateXplain dataset."""

from pathlib import Path

import pandas as pd

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.json"


def main() -> None:
    posts = pd.read_json(DATASET_PATH, orient="index")

    preview = posts.head(10).copy()
    preview["text"] = preview["post_tokens"].str.join(" ")

    print(f"First 10 of {len(posts):,} posts")
    print(preview[["post_id", "text"]].to_string(index=False))


if __name__ == "__main__":
    main()
