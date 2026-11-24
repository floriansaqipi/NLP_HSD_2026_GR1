"""Fine-tune and validate DistilBERT on the existing HateXplain splits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from modeling.data import load_modeling_data
from modeling.transformer_data import MAX_LENGTH, TokenizedPosts, load_tokenizer, token_lengths
from modeling.transformer_training import (
    EFFECTIVE_BATCH_SIZE,
    SMOKE_STEPS,
    smoke_train,
    training_settings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "preprocessed" / "06_model_handoff.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run four training steps.")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--cpu", action="store_true", help="Use CPU even if CUDA is available.")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("Use --smoke to exercise the training setup.")
    return args


def main() -> None:
    args = parse_args()
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    print(f"Device: {'CUDA' if use_cuda else 'CPU'}. Batch size: {args.batch_size}.")

    train, validation = load_modeling_data(DATASET_PATH)
    tokenizer = load_tokenizer()
    train_lengths = token_lengths(tokenizer, train["text"].tolist())
    val_lengths = token_lengths(tokenizer, validation["text"].tolist())
    for name, lengths in (("Training", train_lengths), ("Validation", val_lengths)):
        truncated = sum(length > MAX_LENGTH for length in lengths)
        print(f"{name}: {len(lengths):,} posts, {truncated:,} truncated at {MAX_LENGTH}.")

    smoke_posts = train.assign(token_length=train_lengths).nlargest(
        SMOKE_STEPS * EFFECTIVE_BATCH_SIZE, "token_length"
    )
    encoded = TokenizedPosts(
        tokenizer, smoke_posts["text"].tolist(), smoke_posts["label"].tolist()
    )
    with TemporaryDirectory(prefix="hatexplain-smoke-") as directory:
        settings = training_settings(Path(directory), args.batch_size, use_cuda, smoke=True)
        smoke_train(tokenizer, encoded, settings)


if __name__ == "__main__":
    main()
