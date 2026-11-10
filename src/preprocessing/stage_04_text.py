"""Build text columns while preserving the annotated token sequence."""

from unicodedata import normalize

import pandas as pd


def normalize_text(text: str) -> str:
    return " ".join(normalize("NFKC", text).split())


def prepare_text(posts: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    text = posts["post_tokens"].str.join(" ")
    prepared = posts.assign(
        text=text,
        text_normalized=text.map(normalize_text),
        token_count=posts["post_tokens"].str.len(),
    )
    changed = prepared["text"].ne(prepared["text_normalized"]).sum()
    report = "\n".join(
        [
            "## Text preparation",
            "",
            "Joined the original tokens with spaces to create the default model text.",
            f"NFKC and whitespace normalization changed {changed:,} text rows.",
            "The original tokens still define the positions of human highlights.",
        ]
    )
    return prepared, report
