import os
import re
from typing import Optional, Callable
import argparse
import duckdb
import torch
import time
import json
from dataclasses import asdict
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import (
    Trainer,
    TrainingArguments,
    PreTrainedTokenizerFast,
    DataCollatorForLanguageModeling,
    LongformerConfig,
    LongformerForMaskedLM,
    BertConfig,
    BertForMaskedLM,
    TrainerCallback,
)
from champion2vec.experiment_config import ExperimentConfig, load_config, compute_metrics
import logging

logger = logging.getLogger(__name__)

_WS = re.compile(r"\s+")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def normalize_whitespace(s: str) -> str:
    s = "" if s is None else str(s)
    return _WS.sub(" ", s).strip()

# -------------------------
# Text Logging Callback
# -------------------------
class TextLoggingCallback(TrainerCallback):
    """Callback to log training metrics to text file via logger"""
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called after logging"""
        if logs is not None:
            # Filter out None values and format nicely
            log_items = []
            for key, value in logs.items():
                if value is not None:
                    if isinstance(value, float):
                        log_items.append(f"{key}={value:.4f}")
                    else:
                        log_items.append(f"{key}={value}")
            
            if log_items:
                logger.info(" | ".join(log_items))
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Called after evaluation"""
        if metrics is not None:
            logger.info("=" * 80)
            logger.info("EVALUATION RESULTS:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.4f}")
                else:
                    logger.info(f"  {key}: {value}")
            logger.info("=" * 80)
    
    def on_train_end(self, args, state, control, **kwargs):
        """Called at the end of training"""
        logger.info("=" * 80)
        logger.info("TRAINING COMPLETED")
        logger.info(f"Total training steps: {state.global_step}")
        logger.info(f"Best metric: {state.best_metric}")
        logger.info(f"Best model checkpoint: {state.best_model_checkpoint}")
        logger.info("=" * 80)

# -------------------------
# Collator (Longformer needs global attention mask)
# -------------------------
class LongformerMLMCollator(DataCollatorForLanguageModeling):
    def __init__(self, max_allowed_len: int, **kwargs):
        super().__init__(**kwargs)
        self.max_allowed_len = max_allowed_len

    def __call__(self, features):
        batch = super().__call__(features)
        g = torch.zeros_like(batch["attention_mask"])
        g[:, 0] = 1  # [CLS] global
        batch["global_attention_mask"] = g

        padded_len = batch["input_ids"].shape[1]
        if padded_len > self.max_allowed_len:
            # You can raise or just log a warning.
            # Raising makes it impossible to miss.
            raise RuntimeError(
                f"Collated batch padded_len={padded_len} exceeded max_allowed_len={self.max_allowed_len}. "
                f"This can happen if Longformer pads to a multiple of attention_window."
            )

        return batch

# -------------------------
# Tokenizer
# -------------------------
def train_wordlevel_tokenizer(df, text_col: str, min_frequency: int, save_dir: str) -> PreTrainedTokenizerFast:
    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

    backend = Tokenizer(WordLevel(unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()

    trainer = WordLevelTrainer(special_tokens=special_tokens, min_frequency=min_frequency)

    def it():
        for s in df[text_col]:
            s = normalize_whitespace(s)
            if s:
                yield s

    backend.train_from_iterator(it(), trainer=trainer)

    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )

    os.makedirs(save_dir, exist_ok=True)
    tok.save_pretrained(save_dir)
    return tok

# -------------------------
# Dataset tokenization (+ optional chunking)
# -------------------------
def build_tokenized_datasets(
    df,
    text_col: str,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int,    
    chunk_long_sequences: bool,
    test_size: float,
    seed: int,
):
    df = df.copy()
    df[text_col] = df[text_col].map(normalize_whitespace)
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)

    ds = Dataset.from_pandas(df[[text_col]])

    def tok_fn(batch):
        kwargs = dict(
            truncation=True,
            max_length=max_length,
            padding=False,              # dynamic padding in collator
            add_special_tokens=True,
            return_attention_mask=True,
        )
        if chunk_long_sequences:
            kwargs.update(return_overflowing_tokens=True)

        enc = tokenizer(batch[text_col], **kwargs)
        enc.pop("overflow_to_sample_mapping", None)
        return enc

    tokenized = ds.map(tok_fn, batched=True, remove_columns=[text_col], desc="Tokenizing")
    split = tokenized.train_test_split(test_size=test_size, seed=seed)
    return split["train"], split["test"]

# -------------------------
# Model creation (from scratch)
# -------------------------
def build_model_and_collator(cfg: ExperimentConfig, tokenizer: PreTrainedTokenizerFast):
    m = cfg.model
    max_len = cfg.pretrain.max_length

    vocab_size = tokenizer.vocab_size
    max_pos = m.max_position_embeddings or (max_len + 2)
    intermediate = m.intermediate_size or (m.hidden_size * 4)

    model_type = m.model_type.lower()

    if model_type == "longformer":
        # attention_window must be list length == num_hidden_layers
        if m.attention_window is None:
            attention_window = [512] * m.num_hidden_layers
        else:
            attention_window = m.attention_window
        if len(attention_window) != m.num_hidden_layers:
            raise ValueError(
                f"attention_window length {len(attention_window)} != num_hidden_layers {m.num_hidden_layers}"
            )

        config = LongformerConfig(
            vocab_size=vocab_size,
            max_position_embeddings=max_pos,
            hidden_size=m.hidden_size,
            num_hidden_layers=m.num_hidden_layers,
            num_attention_heads=m.num_attention_heads,
            intermediate_size=intermediate,
            hidden_dropout_prob=m.hidden_dropout_prob,
            attention_probs_dropout_prob=m.attention_probs_dropout_prob,
            attention_window=attention_window,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,        
        )
        model = LongformerForMaskedLM(config)
        collator = LongformerMLMCollator(tokenizer=tokenizer, 
                                         mlm=True, 
                                         mlm_probability=cfg.pretrain.mlm_probability, 
                                         pad_to_multiple_of=cfg.model.attention_window[0], # pad to multiple of smallest window size, otherwise done in training                                         
                                         max_allowed_len=cfg.pretrain.max_length # just to make sure that collator doesn't exceed max seq len for any batch
                                        )
        return model, collator

    if model_type == "bert":
        config = BertConfig(
            vocab_size=vocab_size,
            max_position_embeddings=max_pos,
            hidden_size=m.hidden_size,
            num_hidden_layers=m.num_hidden_layers,
            num_attention_heads=m.num_attention_heads,
            intermediate_size=intermediate,
            hidden_dropout_prob=m.hidden_dropout_prob,
            attention_probs_dropout_prob=m.attention_probs_dropout_prob,
            pad_token_id=tokenizer.pad_token_id,
            type_vocab_size=1,
        )
        model = BertForMaskedLM(config)
        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=cfg.pretrain.mlm_probability)
        return model, collator

    raise ValueError(f"Unsupported model_type: {m.model_type}")


def get_dataloader_defaults():
    if torch.cuda.is_available():
        return {"pin_memory": True, "num_workers": 4}
    elif torch.backends.mps.is_available():
        return {"pin_memory": False, "num_workers": 0}
    else:
        return {"pin_memory": False, "num_workers": 0}

def train_with_configuration(
    model,
    collator,
    train_dataset,
    eval_dataset,
    output_dir: str,
    num_train_epochs: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    lr_scheduler_type: str,
    warmup_steps: int,
    weight_decay: float,
    logging_steps: int,
    eval_steps: int,
    save_steps: int,
    eval_strategy: str,
    fp16: bool,
    load_best_model_at_end: bool,
    metric_for_best_model: str,
    test_dataset=None,    
    compute_metrics: Optional[Callable] = None,
    dataloader_num_workers: Optional[int] = None,
    dataloader_pin_memory: Optional[bool] = None,
    resume_from_checkpoint: Optional[str] = None,
    seed: int = 42,
    overwrite_output_dir: bool = False,
    group_by_length: bool = True,
    **kwargs,
):
    if dataloader_pin_memory is None or dataloader_num_workers is None:
        defaults = get_dataloader_defaults()
        dataloader_pin_memory = defaults["pin_memory"] if dataloader_pin_memory is None else dataloader_pin_memory
        dataloader_num_workers = defaults["num_workers"] if dataloader_num_workers is None else dataloader_num_workers

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=overwrite_output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        report_to="none",  # Disable all reporting (including TensorBoard)
        logging_steps=logging_steps,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_steps=save_steps,
        fp16=fp16 and torch.cuda.is_available(),        
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_pin_memory=dataloader_pin_memory,
        seed=seed,
        group_by_length=group_by_length,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[TextLoggingCallback()],  # Add custom text logging callback
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(output_dir)

    if test_dataset is not None:
        test_metrics = trainer.evaluate(test_dataset)
        logger.info("=" * 80)
        logger.info("TEST SET RESULTS:")
        for key, value in test_metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")
        logger.info("=" * 80)
        return trainer, test_metrics

    return trainer

# -------------------------
# One-stop runner 
# -------------------------
def run_one_experiment(cfg: ExperimentConfig) -> Trainer:    
    con = duckdb.connect(database=cfg.data.db_path)
    df = con.execute(f"SELECT * FROM {cfg.data.table}").df()

    if cfg.tokenizer.kind == "wordlevel":
        tok = train_wordlevel_tokenizer(
            df=df,
            text_col=cfg.data.text_col,
            min_frequency=cfg.tokenizer.min_frequency,
            save_dir=cfg.tokenizer.save_dir,
        )
    
    else:
        raise ValueError(f"Unsupported tokenizer kind: {cfg.tokenizer.kind}")
        
    logger.info(f"{cfg.tokenizer.kind} tokenization is completed")
    logger.info("Tokenizer configuration:\n%s", json.dumps(asdict(cfg.tokenizer), indent=2))
    
    train_ds, eval_ds = build_tokenized_datasets(
        df=df,
        text_col=cfg.data.text_col,
        tokenizer=tok,
        max_length=cfg.pretrain.max_length,        
        chunk_long_sequences=cfg.pretrain.chunk_long_sequences,
        test_size=cfg.data.test_size,
        seed=cfg.data.seed,
    )
    logger.info(f"max seq length for tokenized dataset: {cfg.pretrain.max_length}")
    logger.info(f"Tokenized dataset sample sizes: train={len(train_ds)}, eval={len(eval_ds)}")    
    
    model, collator = build_model_and_collator(cfg, tok)

    logger.info(f"Model config arguments: {model.config}")
    logger.info(f"Collator type: {type(collator).__name__}, arguments: {collator.__dict__}")

    trainer = train_with_configuration(
        model=model,
        collator=collator,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        output_dir=cfg.train.output_dir,
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        warmup_steps=cfg.train.warmup_steps,
        weight_decay=cfg.train.weight_decay,
        logging_steps=cfg.train.logging_steps,
        eval_steps=cfg.train.eval_steps,
        save_steps=cfg.train.save_steps,
        eval_strategy=cfg.train.eval_strategy,        
        fp16=cfg.train.fp16,        
        load_best_model_at_end=cfg.train.load_best_model_at_end,
        metric_for_best_model=cfg.train.metric_for_best_model,        
        resume_from_checkpoint=cfg.train.resume_from_checkpoint,
        seed=cfg.data.seed,
        overwrite_output_dir=cfg.train.overwrite_output_dir,
        group_by_length=cfg.train.group_by_length,
        compute_metrics=compute_metrics,
    )

    # Save tokenizer next to the run 
    tok.save_pretrained(os.path.join(cfg.train.output_dir, "tokenizer"))
    return trainer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Config name inside ./configs (e.g. model or model.yaml)")
    args = p.parse_args()
    
    cfg = load_config(args.config)
    
    # Create a timestamp for this experiment run
    timestamp = time.strftime("%Y.%m.%d_%H-%M-%S", time.localtime())
    
    # Single log file for all text logs
    log_filename = f'experiments/logs/{args.config}_{timestamp}.log'
    
    # Ensure parent directory exists
    os.makedirs('experiments/logs', exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(log_filename, mode='w'),
        ]
    )

    logger.info("=" * 80)
    logger.info(f"Starting experiment: {args.config}")
    logger.info(f"Timestamp: {timestamp}")
    logger.info("=" * 80)
    logger.info("Input data configuration:\n%s", json.dumps(asdict(cfg.data), indent=2))

    run_one_experiment(cfg)
    
    logger.info("=" * 80)
    logger.info("Experiment completed successfully!")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()