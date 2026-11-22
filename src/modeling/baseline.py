"""Build the text baseline and read probabilities in project label order."""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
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


def select_baseline(scores_by_model: dict) -> str:
    # The first candidate wins if the validation scores tie.
    return max(
        (UNIGRAM_MODEL, BIGRAM_MODEL),
        key=lambda name: scores_by_model[name]["macro_f1"],
    )


def save_verified_model(
    path: Path, model: Pipeline, validation_texts: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = predict_probabilities(model, validation_texts)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        joblib.dump(model, temporary_path)
        reloaded = joblib.load(temporary_path)
        actual = predict_probabilities(reloaded, validation_texts)
        if not np.array_equal(actual, expected):
            raise RuntimeError("The reloaded baseline produced different probabilities.")
        temporary_path.replace(path)
