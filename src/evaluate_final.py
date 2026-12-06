"""Evaluate the saved HateXplain classifiers on the official test split."""

import argparse
from pathlib import Path

import torch

from explain_distilbert import run_explanations
from modeling.explainability.samples import select_examples
from modeling.final_classification import (
    PREDICTIONS, REPORT_DIR, TRANSFORMER, evaluate_classifiers, load_official_test,
)
from modeling.final_protocol import DATASET, DISTILBERT, freeze_protocol, require_frozen_protocol
from modeling.transformer_data import MAX_LENGTH, token_lengths
from modeling.transformer_inference import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def evaluate_test(device: torch.device) -> None:
    require_frozen_protocol(ROOT)
    test = load_official_test(ROOT)
    evaluate_classifiers(ROOT, test, device)

    model, tokenizer = load_checkpoint(ROOT / DISTILBERT, device, eager_attention=True)
    lengths = token_lengths(tokenizer, test["text"].tolist())
    eligible_ids = {
        post_id for post_id, length in zip(test["post_id"], lengths, strict=True)
        if length <= MAX_LENGTH
    }
    examples = select_examples(
        ROOT / DATASET, ROOT / PREDICTIONS,
        split="test", model=TRANSFORMER, eligible_ids=eligible_ids,
    )
    run_explanations(examples, model, tokenizer, ROOT / REPORT_DIR / "explanations", split="test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Verify and record the protocol.")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for inference.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.freeze:
        freeze_protocol(ROOT, device)
    else:
        evaluate_test(device)


if __name__ == "__main__":
    main()
