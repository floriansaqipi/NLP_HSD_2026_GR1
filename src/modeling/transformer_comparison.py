"""Compare a saved DistilBERT model with the existing unigram baseline."""

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import torch

from .baseline import UNIGRAM_MODEL
from .data import LABELS, load_modeling_data
from .metrics import score_predictions
from .report import write_validation_reports
from .transformer_inference import load_checkpoint, predict_probabilities


def baseline_scores(directory: Path, validation: pd.DataFrame) -> dict:
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if (
        metrics["selected_model"] != UNIGRAM_MODEL
        or metrics["scored_split"] != "val"
        or tuple(metrics["label_order"]) != LABELS
    ):
        raise ValueError("Expected the unigram baseline and shared validation label order.")

    baseline_rows = []
    with (directory / "validation_predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            prediction = json.loads(line)
            if prediction["model"] == UNIGRAM_MODEL:
                baseline_rows.append((prediction["post_id"], prediction["true_label"]))
    current_rows = list(zip(validation["post_id"], validation["label"], strict=True))
    if baseline_rows != current_rows:
        raise ValueError("The baseline and transformer validation IDs or labels differ.")
    return metrics["models"][UNIGRAM_MODEL]


def summarize_comparison(results: dict) -> str:
    run = results["training"]
    baseline = results["baseline"]
    model = results["distilbert"]
    hate = LABELS.index("hatespeech")
    offensive = LABELS.index("offensive")

    lines = [
        "# HateXplain DistilBERT validation",
        "",
        f"Compared both models on the same **{run['validation_posts']:,}** validation posts.",
        f"Fit DistilBERT on {run['training_posts']:,} training posts for two epochs "
        f"and selected epoch {run['best_epoch']} by validation macro-F1.",
        f"The {run['max_length']}-token limit truncated {run['truncated_posts']['train']} "
        f"of the training posts and {run['truncated_posts']['val']} of the validation posts.",
        "",
        "| Epoch | Macro-F1 | Accuracy | Validation loss |",
        "|---:|---:|---:|---:|",
    ]
    for epoch in run["epochs"]:
        lines.append(
            f"| {epoch['epoch']} | {epoch['macro_f1']:.4f} | "
            f"{epoch['accuracy']:.4f} | {epoch['loss']:.4f} |"
        )
    lines.extend([
        "",
        "| Model | Macro-F1 | Accuracy | Hate speech → offensive | Offensive → hate speech |",
        "|---|---:|---:|---:|---:|",
    ])
    swaps = []
    for name, scores in (("Unigram TF-IDF", baseline), ("DistilBERT", model)):
        matrix = scores["confusion_matrix"]
        hate_to_offensive = matrix[hate][offensive]
        offensive_to_hate = matrix[offensive][hate]
        swaps.append(hate_to_offensive + offensive_to_hate)
        lines.append(
            f"| {name} | {scores['macro_f1']:.4f} | {scores['accuracy']:.4f} | "
            f"{hate_to_offensive} | {offensive_to_hate} |"
        )
    macro_change = model["macro_f1"] - baseline["macro_f1"]
    lines.extend([
        "",
        f"DistilBERT changed macro-F1 by **{macro_change:+.4f}**. "
        f"Hate-speech/offensive swaps went from **{swaps[0]}** to **{swaps[1]}**.",
        "",
        "| Label | Baseline precision | Baseline recall | Baseline F1 | "
        "DistilBERT precision | DistilBERT recall | DistilBERT F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label in LABELS:
        first = baseline["per_class"][label]
        second = model["per_class"][label]
        lines.append(
            f"| {label} | {first['precision']:.4f} | {first['recall']:.4f} | "
            f"{first['f1-score']:.4f} | {second['precision']:.4f} | "
            f"{second['recall']:.4f} | {second['f1-score']:.4f} |"
        )
    lines.extend([
        "",
        "The metrics file contains the full confusion matrices, label order, "
        "and training configuration. [Unigram baseline](../summary.md)",
    ])
    return "\n".join(lines) + "\n"


def compare_checkpoint(
    dataset: Path, model_dir: Path, baseline_dir: Path, report_dir: Path,
    device: torch.device, batch_size: int,
) -> None:
    train, validation = load_modeling_data(dataset)
    baseline = baseline_scores(baseline_dir, validation)
    run = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
    if run["dataset_sha256"] != sha256(dataset.read_bytes()).hexdigest():
        raise ValueError("The checkpoint was trained on a different dataset snapshot.")
    if (run["training_posts"], run["validation_posts"]) != (len(train), len(validation)):
        raise ValueError("The checkpoint was trained or validated on a different split.")

    model, tokenizer = load_checkpoint(model_dir, device)
    probabilities = predict_probabilities(model, tokenizer, validation["text"].tolist(), batch_size)
    predicted = [LABELS[index] for index in probabilities.argmax(axis=1)]
    scores = score_predictions(validation["label"], predicted)
    results = {
        "scored_split": "val",
        "label_order": list(LABELS),
        "evaluation_device": str(device),
        "evaluation_batch_size": batch_size,
        "training": run,
        "baseline": baseline,
        "distilbert": scores,
    }
    predictions = (
        {
            "model": "distilbert",
            "post_id": post_id,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "probabilities": row,
        }
        for post_id, true_label, predicted_label, row in zip(
            validation["post_id"],
            validation["label"],
            predicted,
            probabilities.astype("float64").round(10).tolist(),
            strict=True,
        )
    )
    write_validation_reports(
        report_dir, results, predictions, summary=summarize_comparison(results)
    )
    print(
        f"Validation macro-F1: unigram {baseline['macro_f1']:.4f}, "
        f"DistilBERT {scores['macro_f1']:.4f}."
    )
