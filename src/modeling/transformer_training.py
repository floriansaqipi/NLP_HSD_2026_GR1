"""Configure DistilBERT training and verify a small training run."""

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
from .transformer_data import LABEL_TO_ID, MODEL_NAME, MODEL_REVISION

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
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )


def smoke_train(tokenizer, training_posts, settings: TrainingArguments) -> None:
    trainer = Trainer(
        model=new_model(),
        args=settings,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        train_dataset=training_posts,
    )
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
