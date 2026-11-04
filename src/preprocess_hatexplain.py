"""Run the HateXplain preprocessing stages in order."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from preprocessing.stage_01_load import load_corpus

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "preprocessed"


def write_output(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / path.name
        temporary_path.write_text(content, encoding="utf-8", newline="\n")
        temporary_path.replace(path)


def write_snapshot(path: Path, posts: pd.DataFrame) -> None:
    records = posts.to_json(orient="records", lines=True, force_ascii=False)
    write_output(path, records)
    print(f"{path.name}: {len(posts):,} posts")


def run_pipeline(raw_dir: Path, output_dir: Path) -> None:
    posts, splits = load_corpus(raw_dir)
    write_snapshot(output_dir / "01_loaded.jsonl", posts)
    print(f"Read {sum(len(ids) for ids in splits.values()):,} split assignments.")


if __name__ == "__main__":
    run_pipeline(RAW_DIR, OUTPUT_DIR)
