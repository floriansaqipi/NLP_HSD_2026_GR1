"""Write readable validation results and per-post predictions."""

from collections.abc import Iterable
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .baseline import BIGRAM_MODEL, UNIGRAM_MODEL
from .data import LABELS


def summarize_validation(results: dict) -> str:
    lines = [
        "# HateXplain baseline validation",
        "",
        f"Fit on {results['training_posts']:,} posts and scored on "
        f"{results['validation_posts']:,} validation posts.",
        "",
        "| Model | Macro-F1 | Accuracy | Hate speech recall |",
        "|---|---:|---:|---:|",
    ]
    models = results["models"]
    for name, scores in models.items():
        recall = scores["per_class"]["hatespeech"]["recall"]
        lines.append(
            f"| {name} | {scores['macro_f1']:.4f} | {scores['accuracy']:.4f} | {recall:.4f} |"
        )

    hate = LABELS.index("hatespeech")
    offensive = LABELS.index("offensive")
    lines.extend(
        [
            "",
            "## Hate speech and offensive language",
            "",
            "Confusion counts below are read from the actual label to the predicted label.",
            "The majority reference predicts the same label for every post.",
            "",
            "| Model | Hate speech → offensive | Offensive → hate speech | Combined |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, scores in models.items():
        matrix = scores["confusion_matrix"]
        missed_hate = matrix[hate][offensive]
        flagged_offensive = matrix[offensive][hate]
        combined = missed_hate + flagged_offensive
        lines.append(f"| {name} | {missed_hate} | {flagged_offensive} | {combined} |")

    words = models[UNIGRAM_MODEL]["confusion_matrix"]
    phrases = models[BIGRAM_MODEL]["confusion_matrix"]
    word_errors = words[hate][offensive] + words[offensive][hate]
    phrase_errors = phrases[hate][offensive] + phrases[offensive][hate]
    lines.extend(
        [
            "",
            f"Adding two-word phrases changed the combined confusion count from "
            f"{word_errors} to {phrase_errors}.",
            "",
            "The metrics JSON records per-class precision, recall, F1, and support, "
            "plus the full confusion matrices and their label order.",
        ]
    )
    selected = results["selected_model"]
    lines.extend(
        [
            "",
            "## Selected baseline",
            "",
            f"Selected **{selected}** by validation macro-F1 "
            f"({models[selected]['macro_f1']:.4f}).",
        ]
    )
    return "\n".join(lines) + "\n"


def write_validation_reports(
    path: Path, results: dict, predictions: Iterable[dict], *, summary: str | None = None
) -> None:
    if summary is None:
        summary = summarize_validation(results)
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as directory:
        temporary = Path(directory)
        (temporary / "summary.md").write_text(
            summary, encoding="utf-8", newline="\n"
        )
        (temporary / "metrics.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        with (temporary / "validation_predictions.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as output:
            for record in predictions:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")

        for name in ("summary.md", "metrics.json", "validation_predictions.jsonl"):
            (temporary / name).replace(path / name)
