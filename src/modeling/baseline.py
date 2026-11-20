"""Build the text baseline and read probabilities in project label order."""

from collections.abc import Sequence

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import LABELS

UNIGRAM_MODEL = "tfidf_unigrams"
BIGRAM_MODEL = "tfidf_unigrams_bigrams"


def make_tfidf_model(ngram_range: tuple[int, int] = (1, 1)) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=str.split,
                    token_pattern=None,
                    lowercase=False,
                    min_df=2,
                    ngram_range=ngram_range,
                ),
            ),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000)),
        ]
    )


def predict_probabilities(
    model: DummyClassifier | Pipeline, texts: Sequence[str]
) -> np.ndarray:
    """Return one probability column per label in LABELS order."""
    model_labels = list(model.classes_)
    if set(model_labels) != set(LABELS):
        raise ValueError("The fitted model does not contain all three project labels.")
    columns = [model_labels.index(label) for label in LABELS]
    return model.predict_proba(texts)[:, columns]
