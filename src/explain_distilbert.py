"""Compare SHAP, LIME, and attention on the fixed HateXplain validation sample."""

import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from modeling.explainability.attention_method import explain_attention
from modeling.explainability.figures import write_attention_heatmap
from modeling.explainability.lime_method import explain_lime
from modeling.explainability.samples import select_examples
from modeling.explainability.shap_method import explain_shap
from modeling.transformer_inference import attention_for_text, load_checkpoint, predict_probabilities

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "data" / "preprocessed" / "06_model_handoff.jsonl"
PREDICTIONS = PROJECT_ROOT / "reports" / "modeling" / "distilbert" / "validation_predictions.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports" / "explainability"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "modeling" / "distilbert"


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(path)


def write_sample(examples) -> None:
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


def explain_posts(method: str, examples, explain) -> list[dict]:
    records = []
    for index, post in enumerate(examples, start=1):
        result = explain(post)
        scores = np.asarray(result["scores"])
        if scores.shape != (len(post.tokens),) or not np.isfinite(scores).all():
            raise ValueError(f"{method} scores do not align with post {post.post_id}.")
        records.append(
            {"post_id": post.post_id, "target_label": post.predicted_label, **result}
        )
        if index % 10 == 0:
            print(f"{method}: {index}/{len(examples)} posts")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-only", action="store_true", help="Write the sample manifest.")
    parser.add_argument("--method", choices=("all", "shap", "lime", "attention"), default="all")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for inference.")
    args = parser.parse_args()

    examples = select_examples(DATASET, PREDICTIONS)
    write_sample(examples)
    if args.sample_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, tokenizer = load_checkpoint(MODEL_DIR, device, eager_attention=True)
    predict = partial(predict_probabilities, model, tokenizer, batch_size=16)
    original = predict([post.text for post in examples])
    np.testing.assert_allclose(
        original, [post.probabilities for post in examples], atol=1e-5, rtol=1e-5
    )
    print(f"Explaining DistilBERT on {device}.")
    methods = {
        "shap": lambda post: explain_shap(post, predict, tokenizer.mask_token),
        "lime": lambda post: explain_lime(post, predict, tokenizer.mask_token),
        "attention": lambda post: explain_attention(post, model, tokenizer),
    }
    for method, explain in methods.items():
        if args.method in ("all", method):
            records = explain_posts(method, examples, explain)
            write_jsonl(REPORT_DIR / f"{method}_scores.jsonl", records)
    if args.method in ("all", "attention"):
        example = next(post for post in examples if post.group == "correct_hatespeech")
        write_attention_heatmap(
            REPORT_DIR / "figures" / "attention_heatmap.png",
            attention_for_text(model, tokenizer, example.text),
        )


if __name__ == "__main__":
    main()
