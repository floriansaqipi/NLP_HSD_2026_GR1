"""Configure DistilBERT training and verify a small training run."""

import json
import math
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import LABELS
from .metrics import score_predictions
from .transformer_data import LABEL_TO_ID, MAX_LENGTH, MODEL_NAME, MODEL_REVISION

SEED = 42
LEARNING_RATE = 2e-5
EPOCHS = 2
EFFECTIVE_BATCH_SIZE = 16
SMOKE_STEPS = 4


def new_model():
    set_seed(SEED)
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        use_safetensors=True,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID,
    )


def training_settings(
    directory: Path, batch_size: int, use_cuda: bool, smoke: bool
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(directory),
        max_steps=SMOKE_STEPS if smoke else -1,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=EFFECTIVE_BATCH_SIZE // batch_size,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        use_cpu=not use_cuda,
        fp16=use_cuda,
        seed=SEED,
        data_seed=SEED,
        dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda,
        logging_steps=1 if smoke else 100,
        logging_nan_inf_filter=False,
        eval_strategy="no" if smoke else "epoch",
        save_strategy="no" if smoke else "epoch",
        load_best_model_at_end=not smoke,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        save_only_model=True,
        report_to="none",
        disable_tqdm=True,
    )


def compute_metrics(result) -> dict:
    actual = [LABELS[index] for index in result.label_ids]
    predictions = [LABELS[index] for index in result.predictions.argmax(axis=1)]
    scores = score_predictions(actual, predictions)
    return {"macro_f1": scores["macro_f1"], "accuracy": scores["accuracy"]}


def build_trainer(tokenizer, training_posts, settings: TrainingArguments, validation_posts=None):
    return Trainer(
        model=new_model(),
        args=settings,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        train_dataset=training_posts,
        eval_dataset=validation_posts,
        compute_metrics=compute_metrics if validation_posts is not None else None,
    )


def smoke_train(tokenizer, training_posts, settings: TrainingArguments) -> None:
    trainer = build_trainer(tokenizer, training_posts, settings)
    result = trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    if result.global_step != SMOKE_STEPS or len(losses) != SMOKE_STEPS:
        raise RuntimeError("The smoke run did not record all four optimizer steps.")
    if not all(math.isfinite(loss) for loss in losses) or not math.isfinite(result.training_loss):
        raise RuntimeError("The smoke run recorded a non-finite loss.")

    print(f"Smoke run completed {result.global_step} optimizer steps.")
    if settings.device.type == "cuda":
        peak_mib = torch.cuda.max_memory_reserved() / 1024**2
        print(f"Peak CUDA memory reserved: {peak_mib:.0f} MiB.")


def best_epoch(epochs: list[dict]) -> dict:
    # The earliest epoch wins if both have the same macro-F1.
    return max(epochs, key=lambda entry: entry["macro_f1"])


def fit_and_export(
    tokenizer, training_posts, validation_posts, settings: TrainingArguments,
    export_dir: Path, dataset_sha256: str, truncated_posts: dict[str, int],
) -> None:
    trainer = build_trainer(tokenizer, training_posts, settings, validation_posts)
    result = trainer.train()
    epochs = [
        {
            "epoch": int(entry["epoch"]),
            "step": entry["step"],
            "macro_f1": entry["eval_macro_f1"],
            "accuracy": entry["eval_accuracy"],
            "loss": entry["eval_loss"],
        }
        for entry in trainer.state.log_history
        if "eval_macro_f1" in entry
    ]
    logged_losses = [
        entry["loss"] for entry in trainer.state.log_history if "loss" in entry
    ]
    if [entry["epoch"] for entry in epochs] != list(range(1, EPOCHS + 1)):
        raise RuntimeError("Expected validation results for both training epochs.")
    if not all(math.isfinite(loss) for loss in [result.training_loss, *logged_losses]):
        raise RuntimeError("The training run recorded a non-finite loss.")

    selected = best_epoch(epochs)
    expected_checkpoint = f"checkpoint-{selected['step']}"
    if Path(trainer.state.best_model_checkpoint or "").name != expected_checkpoint:
        raise RuntimeError("Trainer did not load the epoch selected by validation macro-F1.")

    trainer.model.save_pretrained(export_dir, safe_serialization=True)
    tokenizer.save_pretrained(export_dir)
    run = {
        "pretrained_model": MODEL_NAME,
        "pretrained_revision": MODEL_REVISION,
        "dataset_sha256": dataset_sha256,
        "scored_split": "val",
        "label_order": list(LABELS),
        "training_posts": len(training_posts),
        "validation_posts": len(validation_posts),
        "max_length": MAX_LENGTH,
        "truncated_posts": truncated_posts,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "device": str(settings.device),
        "mixed_precision": "fp16" if settings.fp16 else "fp32",
        "batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "epochs": epochs,
        "best_epoch": selected["epoch"],
    }
    (export_dir / "run.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Selected epoch {selected['epoch']} (validation macro-F1 {selected['macro_f1']:.4f}).")
