import os
from typing import Optional, Callable

import torch
from tqdm.auto import tqdm

from transformers import (
    Trainer,
    TrainingArguments,
    TrainerCallback,
)


class TqdmCallback(TrainerCallback):
    """Simple tqdm callback to show a progress bar during training.

    Note: Hugging Face Trainer already prints progress, but this callback
    provides an alternative tqdm display that updates per step. It avoids
    computing total steps when not available.
    """

    def __init__(self):
        self._tq = None

    def on_train_begin(self, args, state, control, **kwargs):
        # state.max_steps might be 0 (not set), so allow unknown total
        total = state.max_steps if getattr(state, "max_steps", 0) > 0 else None
        self._tq = tqdm(total=total, desc="Training", unit="step")

    def on_step_end(self, args, state, control, **kwargs):
        if self._tq is None:
            return
        # state.global_step increments after a completed training step
        self._tq.update(1)

    def on_train_end(self, args, state, control, **kwargs):
        if self._tq is not None:
            self._tq.close()


def train_with_configuration(
    model,
    collator,
    train_dataset,
    eval_dataset=None,
    test_dataset=None,
    compute_metrics: Optional[Callable] = None,
    output_dir: str = "./artifacts/longformer_pretraining",
    num_train_epochs: int = 10,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 2e-5,
    lr_scheduler_type: str = "constant",
    warmup_steps: int = 0,
    weight_decay: float = 0.0,
    logging_dir: str = "./artifacts/logs",
    logging_steps: int = 50,
    eval_steps: Optional[int] = None,
    save_steps: int = 50,
    eval_strategy: str = "steps",
    save_total_limit: int = 2,
    fp16: bool = True,
    report_to: str = "tensorboard",
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = "eval_loss",
    dataloader_num_workers: Optional[int] = None,
    dataloader_pin_memory: Optional[bool] = None,
    resume_from_checkpoint: Optional[str] = None,
    seed: int = 42,
    **kwargs,
):
    """Train a model with a standard configuration and safe defaults.

    This function wraps Hugging Face Trainer, sets device-aware dataloader
    options, attaches a small tqdm callback, runs training, and saves the
    model, tokenizer (if available on the collator), and config to
    `output_dir` so training can be resumed after kernel restarts.

    Returns the Trainer instance.
    """

    # Device-aware defaults for dataloader options
    if dataloader_pin_memory is None or dataloader_num_workers is None:
        if torch.cuda.is_available():
            if dataloader_pin_memory is None:
                dataloader_pin_memory = True
            if dataloader_num_workers is None:
                dataloader_num_workers = 4
        elif torch.backends.mps.is_available():
            # MPS doesn't support pinned memory; be conservative with workers
            if dataloader_pin_memory is None:
                dataloader_pin_memory = False
            if dataloader_num_workers is None:
                dataloader_num_workers = 0
        else:
            if dataloader_pin_memory is None:
                dataloader_pin_memory = False
            if dataloader_num_workers is None:
                dataloader_num_workers = 0

    # Make sure output_dir exists
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        logging_dir=logging_dir,
        logging_steps=logging_steps,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        fp16=fp16 and torch.cuda.is_available(),
        report_to=report_to,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_pin_memory=dataloader_pin_memory,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[TqdmCallback()],
    )

    # Optionally resume from a checkpoint path
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # After training, save artifacts so we can resume or use the model later
    trainer.save_model(output_dir)

    # Optionally evaluate on test dataset if provided
    if test_dataset is not None:
        test_metrics = trainer.evaluate(test_dataset)
        return trainer, test_metrics

    return trainer
