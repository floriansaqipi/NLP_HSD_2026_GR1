"""Run the HateXplain preprocessing stages in order."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from preprocessing.stage_01_load import load_corpus
from preprocessing.stage_02_data_quality import validate_corpus
from preprocessing.stage_03_label_cleaning import prepare_labels
from preprocessing.stage_04_text_transformation import prepare_text
from preprocessing.stage_05_deduplication import deduplicate_posts
from preprocessing.stage_06_outlier_flagging import flag_length_outliers

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "preprocessed"
EXCLUSION_LOG = PROJECT_DIR / "reports" / "preprocessing" / "exclusions.jsonl"


def write_jsonl(path: Path, rows: pd.DataFrame) -> None:
    records = ""
    if not rows.empty:
        records = rows.to_json(orient="records", lines=True, force_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / path.name
        temporary_path.write_text(records, encoding="utf-8", newline="\n")
        temporary_path.replace(path)


def run_pipeline(raw_dir: Path, output_dir: Path, exclusion_log: Path) -> None:
    # 1. Load the original posts and official split assignments.
    loaded, splits = load_corpus(raw_dir)

    # 2. Validate IDs, tokens, votes, and masks, then attach split assignments.
    validated = validate_corpus(loaded, splits)

    # 3. Resolve labels by majority vote and flag usable human highlights.
    labeled, label_exclusions = prepare_labels(validated)

    # 4. Build joined and normalized text and count the original tokens.
    prepared = prepare_text(labeled)

    # 5. Deduplicate training text and prevent overlap across splits.
    split_cleaned, duplicate_exclusions = deduplicate_posts(prepared)

    # 6. Use training lengths to flag unusually short or long posts.
    handoff = flag_length_outliers(split_cleaned)

    snapshots = [
        ("01_loaded.jsonl", loaded),
        ("02_validated.jsonl", validated),
        ("03_labeled.jsonl", labeled),
        ("04_text_prepared.jsonl", prepared),
        ("05_split_cleaned.jsonl", split_cleaned),
        ("06_model_handoff.jsonl", handoff),
    ]
    for filename, posts in snapshots:
        write_jsonl(output_dir / filename, posts)
        print(f"{filename}: {len(posts):,} posts")

    exclusions = pd.DataFrame(
        label_exclusions + duplicate_exclusions,
        columns=["post_id", "official_split", "reason"],
    )
    write_jsonl(exclusion_log, exclusions)
    print(f"{exclusion_log.name}: {len(exclusions):,} excluded posts")


if __name__ == "__main__":
    run_pipeline(RAW_DIR, OUTPUT_DIR, EXCLUSION_LOG)
