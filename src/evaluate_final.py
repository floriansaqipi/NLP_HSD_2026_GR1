"""Evaluate the saved HateXplain classifiers on the official test split."""

import argparse
from pathlib import Path

import torch

from modeling.final_protocol import freeze_protocol

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Verify and record the protocol.")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for inference.")
    args = parser.parse_args()
    if not args.freeze:
        parser.error("Use --freeze to verify the saved models and record the protocol.")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    freeze_protocol(ROOT, device)


if __name__ == "__main__":
    main()
