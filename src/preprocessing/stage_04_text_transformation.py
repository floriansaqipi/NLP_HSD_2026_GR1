"""Build text columns and token counts from the original tokens."""

from unicodedata import normalize

import pandas as pd


def normalize_text(text: str) -> str:
    return " ".join(normalize("NFKC", text).split())


def prepare_text(posts: pd.DataFrame) -> pd.DataFrame:
    text = posts["post_tokens"].str.join(" ")
    return posts.assign(
        text=text,
        text_normalized=text.map(normalize_text),
        token_count=posts["post_tokens"].str.len(),
    )
