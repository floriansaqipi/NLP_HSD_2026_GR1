"""Train and validate the first HateXplain classifiers on CPU."""

from pathlib import Path

from sklearn.dummy import DummyClassifier

from modeling.baseline import make_tfidf_model, predict_probabilities
from modeling.data import LABELS, load_modeling_data
from modeling.metrics import score_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "preprocessed" / "06_model_handoff.jsonl"


def main() -> None:
    train, validation = load_modeling_data(DATASET_PATH)
    training_texts = train["text"].tolist()
    validation_texts = validation["text"].tolist()
    print(f"Training on {len(train):,} posts and validating on {len(validation):,} posts.")

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf_unigrams": make_tfidf_model(),
    }
    for name, model in models.items():
        model.fit(training_texts, train["label"])
        probabilities = predict_probabilities(model, validation_texts)
        predictions = [LABELS[index] for index in probabilities.argmax(axis=1)]
        metrics = score_predictions(validation["label"], predictions)
        print(f"{name} validation macro-F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
