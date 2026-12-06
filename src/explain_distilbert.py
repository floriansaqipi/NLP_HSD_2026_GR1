"""Compare SHAP, LIME, and attention on the fixed HateXplain validation sample."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from modeling.explainability.attention_method import explain_attention
from modeling.explainability.evaluation import (
    RANDOM_MASKS,
    TOKENS_TO_MASK,
    average_scores,
    evaluate_explanations,
)
from modeling.explainability.figures import write_attention_heatmap, write_token_figure
from modeling.explainability.lime_method import LIME_SAMPLES, explain_lime
from modeling.explainability.report import FIGURE_GROUPS, summarize
from modeling.explainability.samples import SAMPLE_GROUPS, SEED, select_examples
from modeling.explainability.shap_method import PERMUTATION_PASSES, explain_shap
from modeling.transformer_inference import (
    attention_for_text,
    load_checkpoint,
    predict_probabilities,
)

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


def write_sample(examples, report_dir: Path) -> None:
    write_jsonl(
        report_dir / "sample.jsonl",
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


def explanation_methods(model, tokenizer, predict) -> dict:
    return {
        "shap": lambda post: explain_shap(post, predict, tokenizer.mask_token),
        "lime": lambda post: explain_lime(post, predict, tokenizer.mask_token),
        "attention": lambda post: explain_attention(post, model, tokenizer),
    }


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


def run_explanations(
    examples, model, tokenizer, report_dir: Path, *, split: str, method: str = "all"
) -> None:
    split_name = "validation" if split == "val" else split
    write_sample(examples, report_dir)
    print(f"Selected {len(examples)} {split_name} posts.")
    predict = partial(predict_probabilities, model, tokenizer, batch_size=16)
    if examples:
        original = predict([post.text for post in examples])
        np.testing.assert_allclose(
            original, [post.probabilities for post in examples], atol=1e-5, rtol=1e-5
        )
    print(f"Explaining DistilBERT on {model.device}.")
    scores_by_method = {}
    for name, explain in explanation_methods(model, tokenizer, predict).items():
        if method in ("all", name):
            records = explain_posts(name, examples, explain)
            write_jsonl(report_dir / f"{name}_scores.jsonl", records)
            scores_by_method[name] = {row["post_id"]: row["scores"] for row in records}

    representatives = {}
    for post in examples:
        representatives.setdefault(post.group, post)
    if method in ("all", "attention"):
        example = representatives.get("correct_hatespeech")
        heatmap = report_dir / "figures" / "attention_heatmap.png"
        if example is not None:
            write_attention_heatmap(heatmap, attention_for_text(model, tokenizer, example.text))
        else:
            heatmap.unlink(missing_ok=True)
    if method == "all":
        write_comparison(
            examples, scores_by_method, predict, tokenizer.mask_token, report_dir, split
        )
        for group in FIGURE_GROUPS:
            path = report_dir / "figures" / f"{group}.png"
            if group in representatives:
                post = representatives[group]
                write_token_figure(
                    path, post,
                    {name: scores[post.post_id] for name, scores in scores_by_method.items()},
                )
            else:
                path.unlink(missing_ok=True)
        print(f"Compared all three methods on {len(examples)} {split_name} posts.")


def write_comparison(examples, scores_by_method, predict, mask_token, report_dir, split) -> None:
    results = evaluate_explanations(examples, scores_by_method, predict, mask_token)
    metrics = {
        "split": split,
        "sample_posts": len(examples),
        "seed": SEED,
        "mask_token": mask_token,
        "shap_permutation_passes": PERMUTATION_PASSES,
        "lime_samples": LIME_SAMPLES,
        "tokens_to_mask": TOKENS_TO_MASK,
        "random_masks": RANDOM_MASKS,
        "methods": average_scores(results),
    }
    if split == "test":
        counts = Counter(post.group for post in examples)
        metrics["sample_groups"] = [
            {"group": group, "quota": quota, "sampled": counts[group]}
            for group, _, _, quota in SAMPLE_GROUPS
        ]
    write_jsonl(report_dir / "masking_results.jsonl", results)
    with TemporaryDirectory(dir=report_dir) as directory:
        temporary = Path(directory)
        (temporary / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        (temporary / "summary.md").write_text(
            summarize(metrics), encoding="utf-8", newline="\n"
        )
        for name in ("metrics.json", "summary.md"):
            (temporary / name).replace(report_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-only", action="store_true", help="Write the sample manifest.")
    parser.add_argument("--method", choices=("all", "shap", "lime", "attention"), default="all")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for inference.")
    args = parser.parse_args()

    examples = select_examples(DATASET, PREDICTIONS)
    if args.sample_only:
        write_sample(examples, REPORT_DIR)
        print(f"Selected {len(examples)} validation posts.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, tokenizer = load_checkpoint(MODEL_DIR, device, eager_attention=True)
    run_explanations(examples, model, tokenizer, REPORT_DIR, split="val", method=args.method)


if __name__ == "__main__":
    main()
