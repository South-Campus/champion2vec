import os
from typing import Optional, Callable
import argparse
import duckdb
import torch
import time
import json
from dataclasses import asdict
from datasets import Dataset
from transformers import (
    Trainer,
    TrainingArguments,
    PreTrainedTokenizerFast,
    DataCollatorForLanguageModeling,
    LongformerConfig,
    LongformerForMaskedLM,
    BertConfig,
    BertForMaskedLM,
)
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from champion2vec.experiment_config import ExperimentConfig, load_config, compute_metrics
import champion2vec.constants as const
import logging

logger = logging.getLogger(__name__)

def _format_log_items(logs: dict) -> str:
    log_items = []
    for key, value in logs.items():
        if value is None:
            continue
        if isinstance(value, float):
            log_items.append(f"{key}={value:.4f}")
        else:
            log_items.append(f"{key}={value}")
    return " | ".join(log_items)


def _log_eval_metrics(logs: dict) -> None:
    eval_metrics = {k: v for k, v in logs.items() if k.startswith("eval_")}
    if eval_metrics:
        logger.info("=" * 80)
        logger.info("EVALUATION RESULTS:")
        for key, value in eval_metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")
        logger.info("=" * 80)


class FileLoggingTrainer(Trainer):
    """Trainer that mirrors log events into the run log file without callbacks."""

    def log(self, logs, start_time=None):
        super().log(logs, start_time=start_time)
        log_line = _format_log_items(logs)
        if log_line:
            logger.info(log_line)
        _log_eval_metrics(logs)


def _log_training_summary(trainer: Trainer) -> None:
    state = trainer.state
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
def build_tokenizer(vocab_name: str) -> PreTrainedTokenizerFast:
    """Load vocab JSON and wrap into PreTrainedTokenizerFast for HF Trainer compatibility."""
    vocab_path = const.ARTIFACTS_DIR / f"{vocab_name}.json"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab file not found: {vocab_path}")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    backend = HFTokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()

    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", # automatically puts CLS and SEP tokens around each sequence, and handles truncation if needed
        special_tokens=[
            ("[CLS]", vocab["[CLS]"]),
            ("[SEP]", vocab["[SEP]"]),
        ],
    )

    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    
    return tok

# -------------------------
# Dataset tokenization 
# -------------------------
def build_tokenized_datasets(
    df,
    text_col: str,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int,    
    test_size: float,
    seed: int,
):
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str).str.split().str.join(" ")
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)

    ds = Dataset.from_pandas(df[[text_col]])

    def tok_fn(batch):
        return tokenizer(
            batch[text_col],
            truncation=True, # sequences longer than max_length will be truncated, but shorter ones won't be padded (padding done in collator)
            max_length=max_length,
            padding=False,  # dynamic padding in collator (collator will pad to max length in batch, max length will differ per batch, but will never exceed max_length for any batch)
            add_special_tokens=True, 
            return_attention_mask=True, # attention mask 1/0 for real tokens vs padding, needed for attention mechanisms to ignore padded tokens
        )

    tokenized = ds.map(tok_fn, batched=True, remove_columns=[text_col], desc="Tokenizing")
    split = tokenized.train_test_split(test_size=test_size, seed=seed)
    return split["train"], split["test"]

# -------------------------
# Collation
# -------------------------
def build_collator(cfg: ExperimentConfig, tokenizer: PreTrainedTokenizerFast):
    model_type = cfg.model.model_type
    if model_type == "longformer":
        attention_window = _resolve_longformer_attention_window(cfg)
        return LongformerMLMCollator(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.pretrain.mlm_probability,
            pad_to_multiple_of=attention_window[0],  # keep padding aligned with Longformer window
            max_allowed_len=cfg.pretrain.max_length,
        )

    if model_type == "bert":
        return DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.pretrain.mlm_probability,
        )

    raise ValueError(f"Unsupported model_type: {cfg.model.model_type}")


# -------------------------
# Create Model with Pretraining Config 
# -------------------------
def _resolve_longformer_attention_window(cfg: ExperimentConfig) -> list[int]:
    m = cfg.model
    attention_window = m.attention_window
    if attention_window is None:
        raise ValueError("attention_window is required for longformer")
    if len(attention_window) != m.num_hidden_layers:
        raise ValueError(
            f"attention_window length {len(attention_window)} != num_hidden_layers {m.num_hidden_layers}"
        )
    return attention_window


def create_model(cfg: ExperimentConfig, tokenizer: PreTrainedTokenizerFast):
    m = cfg.model
    model_type = m.model_type
    intermediate = m.hidden_size * 4
    max_pos = m.max_position_embeddings

    if model_type == "longformer":
        # Longformer (RoBERTa-style positions) needs extra slots beyond sequence length.
        max_pos = cfg.pretrain.max_length + 2
    else:
        max_pos = cfg.pretrain.max_length

    hidden_dropout = 0.1 if m.hidden_dropout_prob is None else m.hidden_dropout_prob

    base_kwargs = dict(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=max_pos,
        hidden_size=m.hidden_size,
        num_hidden_layers=m.num_hidden_layers,
        num_attention_heads=m.num_attention_heads,
        intermediate_size=intermediate,
        hidden_dropout_prob=hidden_dropout,
        pad_token_id=tokenizer.pad_token_id,
    )

    if model_type == "longformer":
        attention_dropout = (
            hidden_dropout
            if m.attention_probs_dropout_prob is None
            else m.attention_probs_dropout_prob
        )
        config = LongformerConfig(
            **base_kwargs,
            attention_probs_dropout_prob=attention_dropout,
            attention_window=_resolve_longformer_attention_window(cfg),
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
        )
        return LongformerForMaskedLM(config)

    if model_type == "bert":
        config = BertConfig(
            **base_kwargs,
            type_vocab_size=1,
        )
        return BertForMaskedLM(config)

    raise ValueError(f"Unsupported model_type: {m.model_type}")

def train_with_configuration(
    model,
    collator,
    train_dataset,
    eval_dataset,
    test_dataset,    
    output_dir: str,
    num_train_epochs: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    lr_scheduler_type: str,    
    weight_decay: float,
    logging_steps: int,
    eval_steps: int,
    save_steps: int,
    eval_strategy: str,
    fp16: bool,
    load_best_model_at_end: bool,
    metric_for_best_model: str,    
    compute_metrics: Optional[Callable] = None,    
    resume_from_checkpoint: Optional[str] = None,
    seed: int = 42,
    overwrite_output_dir: bool = False,
    group_by_length: bool = True,
    **kwargs,
):
    cuda_enabled = torch.cuda.is_available()
    dataloader_pin_memory = cuda_enabled
    dataloader_num_workers = (4 if cuda_enabled else 0) 

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=overwrite_output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,        
        weight_decay=weight_decay,
        report_to="none",  # Disable all reporting (including TensorBoard)
        logging_steps=logging_steps,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_steps=save_steps,
        fp16=fp16 if cuda_enabled else False,     
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_pin_memory=dataloader_pin_memory,
        seed=seed,
        group_by_length=group_by_length,
    )

    trainer = FileLoggingTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(output_dir)
    _log_training_summary(trainer)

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

    tok = build_tokenizer(
        vocab_name=cfg.pretrain.vocab,        
    )
        
    logger.info("Word-level tokenization is completed with vocab: %s", cfg.pretrain.vocab)                    
    
    train_ds, eval_ds = build_tokenized_datasets(
        df=df,
        text_col=cfg.data.text_col,
        tokenizer=tok,
        max_length=cfg.pretrain.max_length,                
        test_size=cfg.data.test_size,
        seed=cfg.data.seed,
    )
    logger.info(f"max seq length for tokenized dataset: {cfg.pretrain.max_length}")
    logger.info(f"Tokenized dataset sample sizes: train={len(train_ds)}, eval={len(eval_ds)}")    
    
    model = create_model(cfg, tok)
    collator = build_collator(cfg, tok)

    logger.info(f"Model config arguments: {model.config}")
    logger.info(f"Collator type: {type(collator).__name__}, arguments: {collator.__dict__}")

    trainer = train_with_configuration(
        model=model,
        collator=collator,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        test_dataset=None, 
        output_dir=cfg.train.output_dir,
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        lr_scheduler_type=cfg.train.lr_scheduler_type,        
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
