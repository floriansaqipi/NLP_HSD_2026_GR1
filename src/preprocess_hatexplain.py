"""Run the HateXplain preprocessing stages in order."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from preprocessing.stage_01_load import load_corpus
from preprocessing.stage_02_validate import validate_corpus
from preprocessing.stage_03_labels import prepare_labels
from preprocessing.stage_04_text import prepare_text
from preprocessing.stage_05_splits import clean_splits
from preprocessing.stage_06_handoff import prepare_handoff

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "preprocessed"
REPORT_DIR = PROJECT_DIR / "reports" / "preprocessing"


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


def run_pipeline(raw_dir: Path, output_dir: Path, report_dir: Path) -> None:
    loaded, splits = load_corpus(raw_dir)
    validated, quality_report = validate_corpus(loaded, splits)
    labeled, label_exclusions, label_report = prepare_labels(validated)
    prepared, text_report = prepare_text(labeled)
    split_cleaned, split_exclusions, split_report = clean_splits(prepared)
    handoff, handoff_report = prepare_handoff(split_cleaned)

    snapshots = [
        ("01_loaded.jsonl", loaded),
        ("02_validated.jsonl", validated),
        ("03_labeled.jsonl", labeled),
        ("04_text_prepared.jsonl", prepared),
        ("05_split_cleaned.jsonl", split_cleaned),
        ("06_model_handoff.jsonl", handoff),
    ]
    for filename, posts in snapshots:
        write_snapshot(output_dir / filename, posts)

    sections = (
        "# HateXplain preprocessing",
        quality_report,
        label_report,
        text_report,
        split_report,
        handoff_report,
    )
    write_output(report_dir / "summary.md", "\n\n".join(sections) + "\n")
    exclusions = pd.DataFrame(label_exclusions + split_exclusions)
    write_output(
        report_dir / "exclusions.jsonl",
        exclusions.to_json(orient="records", lines=True, force_ascii=False),
    )


if __name__ == "__main__":
    run_pipeline(RAW_DIR, OUTPUT_DIR, REPORT_DIR)
