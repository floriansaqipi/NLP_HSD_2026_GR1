"""Compare SHAP, LIME, and attention on the fixed HateXplain validation sample."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from modeling.explainability.samples import select_examples

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "data" / "preprocessed" / "06_model_handoff.jsonl"
PREDICTIONS = PROJECT_ROOT / "reports" / "modeling" / "distilbert" / "validation_predictions.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports" / "explainability"


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(path)


def main() -> None:
    examples = select_examples(DATASET, PREDICTIONS)
    write_jsonl(
        REPORT_DIR / "sample.jsonl",
        (
            {
                "post_id": post.post_id,
                "group": post.group,
                "true_label": post.true_label,
                "predicted_label": post.predicted_label,
                "probabilities": post.probabilities,
                "human_positions": post.human_positions,
            }
            for post in examples
        ),
    )
    print(f"Selected {len(examples)} validation posts.")


if __name__ == "__main__":
    main()
