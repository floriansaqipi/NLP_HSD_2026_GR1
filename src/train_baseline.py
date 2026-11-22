"""Train and compare the HateXplain baseline candidates on CPU."""

from hashlib import sha256
from pathlib import Path

from sklearn.dummy import DummyClassifier

from modeling.baseline import (
    BIGRAM_MODEL,
    UNIGRAM_MODEL,
    make_tfidf_model,
    predict_probabilities,
    save_verified_model,
    select_baseline,
)
from modeling.data import LABELS, load_modeling_data
from modeling.metrics import score_predictions
from modeling.report import write_validation_reports

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "preprocessed" / "06_model_handoff.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports" / "modeling"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "modeling" / "baseline.joblib"


def main() -> None:
    train, validation = load_modeling_data(DATASET_PATH)
    training_texts = train["text"].tolist()
    validation_texts = validation["text"].tolist()
    print(f"Training on {len(train):,} posts and validating on {len(validation):,} posts.")

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        UNIGRAM_MODEL: make_tfidf_model(),
        BIGRAM_MODEL: make_tfidf_model((1, 2)),
    }
    scores_by_model = {}
    validation_records = []
    for name, model in models.items():
        model.fit(training_texts, train["label"])
        probabilities = predict_probabilities(model, validation_texts)
        predictions = [LABELS[index] for index in probabilities.argmax(axis=1)]
        scores = score_predictions(validation["label"], predictions)
        scores_by_model[name] = scores

        for post_id, actual, predicted, row in zip(
            validation["post_id"],
            validation["label"],
            predictions,
            probabilities.round(10).tolist(),
            strict=True,
        ):
            validation_records.append(
                {
                    "model": name,
                    "post_id": post_id,
                    "true_label": actual,
                    "predicted_label": predicted,
                    "probabilities": row,
                }
            )
        print(f"{name} validation macro-F1: {scores['macro_f1']:.4f}")

    selected = select_baseline(scores_by_model)
    save_verified_model(MODEL_PATH, models[selected], validation_texts)
    results = {
        "dataset": DATASET_PATH.name,
        "dataset_sha256": sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "scored_split": "val",
        "training_posts": len(train),
        "validation_posts": len(validation),
        "label_order": list(LABELS),
        "models": scores_by_model,
        "selected_model": selected,
    }
    write_validation_reports(REPORT_DIR, results, validation_records)
    print(f"Saved {selected} to {MODEL_PATH.relative_to(PROJECT_ROOT)}.")


if __name__ == "__main__":
    main()
