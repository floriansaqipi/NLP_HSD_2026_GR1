"""Fine-tune and validate DistilBERT on the existing HateXplain splits."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from modeling.data import load_modeling_data
from modeling.transformer_comparison import compare_checkpoint
from modeling.transformer_data import MAX_LENGTH, TokenizedPosts, load_tokenizer, token_lengths
from modeling.transformer_verification import verify_explanations
from modeling.transformer_training import (
    EFFECTIVE_BATCH_SIZE,
    SMOKE_STEPS,
    fit_and_export,
    smoke_train,
    training_settings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "preprocessed" / "06_model_handoff.jsonl"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "modeling" / "distilbert"
BASELINE_DIR = PROJECT_ROOT / "reports" / "modeling"
REPORT_DIR = BASELINE_DIR / "distilbert"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Run four training steps.")
    mode.add_argument("--evaluate-only", action="store_true", help="Score the saved checkpoint.")
    mode.add_argument(
        "--verify-explanations", action="store_true", help="Check probabilities and attention."
    )
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--cpu", action="store_true", help="Use CPU even if CUDA is available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    print(f"Device: {'CUDA' if use_cuda else 'CPU'}. Batch size: {args.batch_size}.")

    if args.verify_explanations:
        verify_explanations(
            DATASET_PATH, MODEL_DIR, REPORT_DIR,
            torch.device("cuda" if use_cuda else "cpu"), args.batch_size,
        )
        return
    if args.evaluate_only:
        evaluate_model(args.batch_size, use_cuda)
        return
    if not args.smoke and MODEL_DIR.exists():
        raise FileExistsError("A trained checkpoint already exists. Use --evaluate-only to score it.")

    train, validation = load_modeling_data(DATASET_PATH)
    tokenizer = load_tokenizer()
    train_lengths = token_lengths(tokenizer, train["text"].tolist())
    val_lengths = token_lengths(tokenizer, validation["text"].tolist())
    truncated_posts = {
        "train": sum(length > MAX_LENGTH for length in train_lengths),
        "val": sum(length > MAX_LENGTH for length in val_lengths),
    }
    print(f"Training: {len(train):,} posts, {truncated_posts['train']:,} truncated.")
    print(f"Validation: {len(validation):,} posts, {truncated_posts['val']:,} truncated.")

    if args.smoke:
        run_smoke(tokenizer, train, train_lengths, args.batch_size, use_cuda)
        return

    train_model(tokenizer, train, validation, args.batch_size, use_cuda, truncated_posts)
    evaluate_model(args.batch_size, use_cuda)


def evaluate_model(batch_size: int, use_cuda: bool) -> None:
    compare_checkpoint(
        DATASET_PATH, MODEL_DIR, BASELINE_DIR, REPORT_DIR,
        torch.device("cuda" if use_cuda else "cpu"), batch_size,
    )


def run_smoke(tokenizer, train, lengths, batch_size: int, use_cuda: bool) -> None:

    smoke_posts = train.assign(token_length=lengths).nlargest(
        SMOKE_STEPS * EFFECTIVE_BATCH_SIZE, "token_length"
    )
    encoded = TokenizedPosts(
        tokenizer, smoke_posts["text"].tolist(), smoke_posts["label"].tolist()
    )
    with TemporaryDirectory(prefix="hatexplain-smoke-") as directory:
        settings = training_settings(Path(directory), batch_size, use_cuda, smoke=True)
        smoke_train(tokenizer, encoded, settings)



def train_model(tokenizer, train, validation, batch_size, use_cuda, truncated_posts) -> None:
    train_data = TokenizedPosts(tokenizer, train["text"].tolist(), train["label"].tolist())
    val_data = TokenizedPosts(
        tokenizer, validation["text"].tolist(), validation["label"].tolist()
    )
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_DIR.parent, prefix="distilbert-run-") as directory:
        temporary = Path(directory)
        settings = training_settings(temporary / "checkpoints", batch_size, use_cuda, smoke=False)
        export_dir = temporary / "selected"
        fit_and_export(
            tokenizer,
            train_data,
            val_data,
            settings,
            export_dir,
            sha256(DATASET_PATH.read_bytes()).hexdigest(),
            truncated_posts,
        )
        export_dir.rename(MODEL_DIR)
    print(f"Saved model and tokenizer to {MODEL_DIR.relative_to(PROJECT_ROOT)}.")


if __name__ == "__main__":
    main()
