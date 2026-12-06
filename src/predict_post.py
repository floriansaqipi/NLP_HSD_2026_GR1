"""Classify a short post and show DistilBERT's three token explanations."""

import argparse
from functools import partial
from pathlib import Path

import torch

from explain_distilbert import explanation_methods
from modeling.data import LABELS
from modeling.explainability.evaluation import top_positions
from modeling.explainability.figures import write_token_figure
from modeling.explainability.report import METHOD_NAMES
from modeling.explainability.samples import Example
from modeling.final_protocol import DISTILBERT
from modeling.transformer_data import MAX_LENGTH, token_lengths
from modeling.transformer_inference import load_checkpoint, predict_probabilities

ROOT = Path(__file__).resolve().parents[1]
DEMO_FIGURE = Path("artifacts/modeling/demo/prediction.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="One short post in quotes.")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for inference.")
    args = parser.parse_args()
    tokens = args.text.split()
    if not tokens:
        parser.error("Enter a nonempty post with --text.")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, tokenizer = load_checkpoint(ROOT / DISTILBERT, device, eager_attention=True)
    text = " ".join(tokens)
    length, = token_lengths(tokenizer, [text])
    if length > MAX_LENGTH:
        parser.error(
            f"The post uses {length} subword positions including special tokens. "
            f"Shorten it to at most {MAX_LENGTH}."
        )
    if length == tokenizer.num_special_tokens_to_add():
        parser.error("Enter a post with text the tokenizer can read.")

    predict = partial(predict_probabilities, model, tokenizer, batch_size=16)
    probabilities = predict([text])[0]
    post = Example(
        post_id="demo",
        group="demo",
        tokens=tokens,
        true_label=None,
        predicted_label=LABELS[probabilities.argmax()],
        probabilities=probabilities.tolist(),
        human_positions=[],
    )
    print(f"Predicted class  {post.predicted_label}")
    for label, probability in zip(LABELS, post.probabilities, strict=True):
        print(f"  {label:<11} {probability:.6f}")

    print("\nTop original token positions for the predicted class (one-based)")
    scores = {}
    for method, explain in explanation_methods(model, tokenizer, predict).items():
        scores[method] = explain(post)["scores"]
        print(METHOD_NAMES[method])
        for position in top_positions(scores[method], 5):
            print(f"  {position + 1:>2}. {tokens[position]}  {scores[method][position]:+.6f}")

    write_token_figure(ROOT / DEMO_FIGURE, post, scores)
    print(f"\nSaved highlights to {DEMO_FIGURE}.")


if __name__ == "__main__":
    main()
