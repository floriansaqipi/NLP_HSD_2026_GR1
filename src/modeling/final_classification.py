"""Score both frozen classifiers on the same official test posts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .baseline import UNIGRAM_MODEL, predict_probabilities as predict_baseline
from .data import LABELS, MODEL_COLUMNS, is_nonempty_text
from .final_protocol import (
    BASELINE, BATCH_SIZE, DATASET, DISTILBERT, OFFICIAL_SPLITS, PROTOCOL, TEST_COUNT,
    TRANSFORMER_REPORT, read_json, write_json, write_text,
)
from .metrics import score_predictions
from .transformer_inference import load_checkpoint, predict_probabilities

REPORT_DIR = PROTOCOL.parent
PREDICTIONS = REPORT_DIR / "classification_predictions.jsonl"
TRANSFORMER = "distilbert"
MODEL_NAMES = {UNIGRAM_MODEL: "Unigram TF-IDF", TRANSFORMER: "DistilBERT"}


def official_test_rows(posts: pd.DataFrame, official_ids: list[str]) -> pd.DataFrame:
    if not posts["post_id"].is_unique:
        raise ValueError("The handoff must contain unique post IDs.")
    test = posts.loc[posts["split"].eq("test"), MODEL_COLUMNS].copy()
    if len(test) != len(official_ids) or set(test["post_id"]) != set(official_ids):
        raise ValueError("The handoff test IDs do not match the official test split.")
    if not test["label"].isin(LABELS).all() or not test["text"].map(is_nonempty_text).all():
        raise ValueError("The test split contains an invalid label or empty text.")
    return test


def load_official_test(root: Path) -> pd.DataFrame:
    official_ids = read_json(root / OFFICIAL_SPLITS)["test"]
    if len(official_ids) != TEST_COUNT or len(set(official_ids)) != TEST_COUNT:
        raise ValueError("Expected 1,924 unique IDs in the official test split.")
    return official_test_rows(pd.read_json(root / DATASET, lines=True, dtype=False), official_ids)


def prediction_rows(model: str, test: pd.DataFrame, probabilities: np.ndarray) -> list[dict]:
    if (
        probabilities.shape != (len(test), len(LABELS))
        or not np.isfinite(probabilities).all()
        or not ((0 <= probabilities) & (probabilities <= 1)).all()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError(f"{model} returned invalid class probabilities.")
    predicted = [LABELS[index] for index in probabilities.argmax(axis=1)]
    return [
        {
            "model": model,
            "post_id": post_id,
            "true_label": actual,
            "predicted_label": label,
            "probabilities": scores,
        }
        for post_id, actual, label, scores in zip(
            test["post_id"], test["label"], predicted, probabilities.tolist(), strict=True
        )
    ]


def paired_correctness(actual: list[str], baseline: list[str], transformer: list[str]) -> dict:
    counts = {key: 0 for key in ("both", "baseline_only", "distilbert_only", "neither")}
    outcomes = {(True, True): "both", (True, False): "baseline_only",
                (False, True): "distilbert_only", (False, False): "neither"}
    for label, first, second in zip(actual, baseline, transformer, strict=True):
        counts[outcomes[(label == first, label == second)]] += 1
    return counts


def hate_offensive_swaps(matrix: list[list[int]]) -> dict:
    hate = LABELS.index("hatespeech")
    offensive = LABELS.index("offensive")
    return {
        "hatespeech_as_offensive": matrix[hate][offensive],
        "offensive_as_hatespeech": matrix[offensive][hate],
        "total": matrix[hate][offensive] + matrix[offensive][hate],
    }


def summarize(metrics: dict) -> str:
    lines = [
        "# HateXplain official test evaluation",
        "",
        f"Both frozen classifiers scored the same {metrics['test_posts']:,} official test posts.",
        "Validation macro-F1 is included for reference.",
        "",
        "| Model | Validation macro-F1 | Test macro-F1 | Test accuracy |",
        "|---|---:|---:|---:|",
    ]
    for name, scores in metrics["models"].items():
        lines.append(
            f"| {MODEL_NAMES[name]} | {metrics['validation_macro_f1'][name]:.4f} | "
            f"{scores['macro_f1']:.4f} | {scores['accuracy']:.4f} |"
        )
    lines.extend([
        "",
        "## Hate-speech and offensive confusion on test",
        "",
        "| Model | Hate speech predicted as offensive | Offensive predicted as hate speech | Total |",
        "|---|---:|---:|---:|",
    ])
    for name, scores in metrics["models"].items():
        swaps = scores["hate_offensive_swaps"]
        lines.append(
            f"| {MODEL_NAMES[name]} | {swaps['hatespeech_as_offensive']} | "
            f"{swaps['offensive_as_hatespeech']} | {swaps['total']} |"
        )

    counts = metrics["paired_correctness"]
    lines.extend([
        "",
        f"Both models were correct on {counts['both']:,} posts and both missed "
        f"{counts['neither']:,}. Unigram TF-IDF alone was correct on "
        f"{counts['baseline_only']:,} posts, and DistilBERT alone was correct on "
        f"{counts['distilbert_only']:,}.",
        "",
        "[Per-class metrics and confusion matrices](classification_metrics.json) · "
        "[Per-post predictions](classification_predictions.jsonl)",
    ])
    return "\n".join(lines) + "\n"


def evaluate_classifiers(root: Path, test: pd.DataFrame, device) -> None:
    texts = test["text"].tolist()
    baseline = joblib.load(root / BASELINE)
    model, tokenizer = load_checkpoint(root / DISTILBERT, device)
    rows = {
        UNIGRAM_MODEL: prediction_rows(UNIGRAM_MODEL, test, predict_baseline(baseline, texts)),
        TRANSFORMER: prediction_rows(
            TRANSFORMER, test, predict_probabilities(model, tokenizer, texts, BATCH_SIZE)
        ),
    }
    actual = test["label"].tolist()
    labels = {
        name: [row["predicted_label"] for row in predictions]
        for name, predictions in rows.items()
    }
    scores = {name: score_predictions(actual, predicted) for name, predicted in labels.items()}
    for result in scores.values():
        result["hate_offensive_swaps"] = hate_offensive_swaps(result["confusion_matrix"])
    validation = read_json(root / TRANSFORMER_REPORT / "metrics.json")
    metrics = {
        "split": "test",
        "test_posts": len(test),
        "label_order": list(LABELS),
        "validation_macro_f1": {
            UNIGRAM_MODEL: validation["baseline"]["macro_f1"],
            TRANSFORMER: validation["distilbert"]["macro_f1"],
        },
        "models": scores,
        "paired_correctness": paired_correctness(actual, labels[UNIGRAM_MODEL], labels[TRANSFORMER]),
    }
    write_text(root / PREDICTIONS, "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for predictions in rows.values() for row in predictions
    ))
    write_json(root / REPORT_DIR / "classification_metrics.json", metrics)
    write_text(root / REPORT_DIR / "summary.md", summarize(metrics))
    print(f"Scored {len(test):,} official test posts per classifier.")
