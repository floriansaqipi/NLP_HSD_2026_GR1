"""Score a classifier using one consistent label order."""

from collections.abc import Sequence

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .data import LABELS


def score_predictions(actual: Sequence[str], predicted: Sequence[str]) -> dict:
    report = classification_report(
        actual, predicted, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "accuracy": accuracy_score(actual, predicted),
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
    }
