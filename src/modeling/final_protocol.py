"""Freeze the selected classifiers and evaluation rules before test inference."""

from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from .baseline import UNIGRAM_MODEL, predict_probabilities as predict_baseline
from .data import LABELS, load_modeling_data
from .explainability.evaluation import RANDOM_MASKS, TOKENS_TO_MASK
from .explainability.lime_method import LIME_SAMPLES
from .explainability.samples import SAMPLE_GROUPS, SEED
from .explainability.shap_method import PERMUTATION_PASSES
from .transformer_data import MAX_LENGTH
from .transformer_inference import load_checkpoint, predict_probabilities

DATASET = Path("data/preprocessed/06_model_handoff.jsonl")
OFFICIAL_SPLITS = Path("data/raw/post_id_divisions.json")
BASELINE = Path("artifacts/modeling/baseline.joblib")
DISTILBERT = Path("artifacts/modeling/distilbert")
BASELINE_REPORT = Path("reports/modeling")
TRANSFORMER_REPORT = BASELINE_REPORT / "distilbert"
PROTOCOL = Path("reports/final/protocol.json")
TEST_COUNT = 1924
BATCH_SIZE = 4
FROZEN_FILES = (
    DATASET, OFFICIAL_SPLITS, BASELINE,
    *(DISTILBERT / filename for filename in (
        "model.safetensors", "run.json", "config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
    )),
    *(report / filename for report in (BASELINE_REPORT, TRANSFORMER_REPORT)
      for filename in ("metrics.json", "validation_predictions.jsonl")),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)


def write_json(path: Path, result: dict) -> None:
    write_text(path, json.dumps(result, indent=2, allow_nan=False) + "\n")


def build_protocol(root: Path) -> dict:
    with (root / OFFICIAL_SPLITS).open(encoding="utf-8") as file:
        official_test = json.load(file)["test"]
    if len(official_test) != TEST_COUNT or len(set(official_test)) != TEST_COUNT:
        raise ValueError("Expected 1,924 unique IDs in the official test split.")

    fingerprints = {}
    for path in FROZEN_FILES:
        with (root / path).open("rb") as file:
            fingerprints[path.as_posix()] = file_digest(file, "sha256").hexdigest()
    baseline = read_json(root / BASELINE_REPORT / "metrics.json")
    transformer = read_json(root / TRANSFORMER_REPORT / "metrics.json")
    run = read_json(root / DISTILBERT / "run.json")
    if baseline["selected_model"] != UNIGRAM_MODEL or run["best_epoch"] != 2:
        raise ValueError("Expected the selected unigram pipeline and epoch-2 DistilBERT.")
    if (
        run != transformer["training"]
        or baseline["dataset_sha256"] != fingerprints[DATASET.as_posix()]
        or run["dataset_sha256"] != fingerprints[DATASET.as_posix()]
    ):
        raise ValueError("The saved validation reports refer to different training artifacts.")

    return {
        "split": "test",
        "test_posts": TEST_COUNT,
        "label_order": list(LABELS),
        "models": {"baseline": UNIGRAM_MODEL, "transformer": "distilbert", "best_epoch": 2},
        "sha256": fingerprints,
        "classification_metrics": [
            "macro_f1", "accuracy", "per_class_precision_recall_f1_support",
            "confusion_matrix", "hate_offensive_swaps", "paired_correctness",
        ],
        "explanations": {
            "model": "distilbert",
            "target": "predicted_class",
            "seed": SEED,
            "max_subwords": MAX_LENGTH,
            "groups": [
                {"group": group, "true_label": actual,
                 "predicted_label": predicted, "quota": count}
                for group, actual, predicted, count in SAMPLE_GROUPS
            ],
            "sampling": "Sort by post ID, exclude truncated posts, cap each group at its quota.",
            "human_agreement": "Top-k token F1 on correct hate speech and offensive predictions.",
            "shap_permutation_passes": PERMUTATION_PASSES,
            "lime_samples": LIME_SAMPLES,
            "attention": "Mean last-layer CLS attention projected to original tokens.",
            "top_positions_to_mask": TOKENS_TO_MASK,
            "random_masks": RANDOM_MASKS,
            "mask_token": "[MASK]",
        },
    }


def require_frozen_protocol(root: Path) -> dict:
    path = root / PROTOCOL
    if not path.is_file():
        raise ValueError("Run --freeze before scoring the official test split.")
    frozen = read_json(path)
    if frozen != build_protocol(root):
        raise ValueError("The data, model artifacts, or rules differ from the frozen protocol.")
    return frozen


def check_validation_predictions(path: Path, model_name: str, validation, probabilities) -> None:
    with path.open(encoding="utf-8") as file:
        rows = [row for row in map(json.loads, file) if row["model"] == model_name]
    expected_rows = list(zip(validation["post_id"], validation["label"], strict=True))
    if [(row["post_id"], row["true_label"]) for row in rows] != expected_rows:
        raise ValueError(f"{model_name} validation IDs or labels differ from the handoff.")
    predicted = [LABELS[index] for index in probabilities.argmax(axis=1)]
    if predicted != [row["predicted_label"] for row in rows]:
        raise ValueError(f"{model_name} no longer reproduces the saved validation labels.")
    np.testing.assert_allclose(
        probabilities, [row["probabilities"] for row in rows], atol=1e-5, rtol=1e-5
    )


def freeze_protocol(root: Path, device) -> None:
    path = root / PROTOCOL
    protocol = require_frozen_protocol(root) if path.exists() else build_protocol(root)
    _, validation = load_modeling_data(root / DATASET)
    texts = validation["text"].tolist()
    baseline = joblib.load(root / BASELINE)
    model, tokenizer = load_checkpoint(root / DISTILBERT, device)
    check_validation_predictions(
        root / BASELINE_REPORT / "validation_predictions.jsonl",
        UNIGRAM_MODEL, validation, predict_baseline(baseline, texts),
    )
    check_validation_predictions(
        root / TRANSFORMER_REPORT / "validation_predictions.jsonl",
        "distilbert", validation, predict_probabilities(model, tokenizer, texts, BATCH_SIZE),
    )
    if not path.exists():
        write_json(path, protocol)
    print(f"Both models reproduced {len(validation):,} validation predictions.")
    print(f"Frozen evaluation protocol saved to {PROTOCOL}.")
