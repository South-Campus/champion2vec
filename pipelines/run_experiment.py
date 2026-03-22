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

from sklearn.model_selection import train_test_split

from champion2vec.experiment_config import (
    ExperimentConfig,
    load_config,
    compute_metrics,
)
import champion2vec.constants as const
from champion2vec.events2text import get_non_maskable_tokens, get_grammar_config
import logging

"""
How to run:
    1. Ensure you have a DuckDB file with player_text data in your data directory.
    2. Make sure the config file is set up correctly model.yaml
    2. Run the script from the command line, specifying the database filename:
        uv run pipelines/run_experiment.py --config model.yaml
    4. 
Example:
    uv run pipelines/run_experiment.py --config bert_L4_H256_A4.yaml
"""

logger = logging.getLogger(__name__)


def _format_log_items(logs: dict) -> str:
    log_items = []
    for key, value in logs.items():
        if value is None:
            continue
        if isinstance(value, float):
            if key == "learning_rate":
                log_items.append(f"{key}={value:.6e}")
            else:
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


def _log_device_info() -> None:
    """Log device, GPU, and CUDA information."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        total_mem = props.total_memory / (1024**3)
        cuda_version = torch.version.cuda

        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)

        logger.info("=" * 80)
        logger.info("DEVICE INFORMATION")
        logger.info("Device: CUDA")
        logger.info(f"GPU: {gpu_name}")
        logger.info(f"CUDA version (torch): {cuda_version}")
        logger.info(f"GPU total memory: {total_mem:.2f} GB")
        logger.info(f"GPU memory allocated: {allocated:.2f} GB")
        logger.info(f"GPU memory reserved: {reserved:.2f} GB")
        logger.info("=" * 80)

    else:
        logger.info("=" * 80)
        logger.info("DEVICE INFORMATION")
        logger.info("Device: CPU")
        logger.info("=" * 80)


# -------------------------
# Collator (Longformer needs global attention mask)
# -------------------------
class SelectiveMLMCollator(DataCollatorForLanguageModeling):
    def __init__(self, non_maskable_ids, **kwargs):
        super().__init__(**kwargs)
        self.non_maskable_ids = non_maskable_ids

    def torch_mask_tokens(self, inputs, special_tokens_mask=None, offset_mapping=None):
        labels = inputs.clone()

        probability_matrix = torch.full(labels.shape, self.mlm_probability)

        # prevent masking special tokens like [CLS], [SEP]
        if special_tokens_mask is not None:
            probability_matrix.masked_fill_(special_tokens_mask.bool(), value=0.0)

        # prevent masking your structural tokens
        for token_id in self.non_maskable_ids:
            probability_matrix[inputs == token_id] = 0.0

        masked_indices = torch.bernoulli(probability_matrix).bool()

        labels[~masked_indices] = -100

        # 80% replace with [MASK]
        indices_replaced = (
            torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        )
        inputs[indices_replaced] = self.tokenizer.mask_token_id

        # 10% replace with random token
        indices_random = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        random_words = torch.randint(
            self.tokenizer.vocab_size, labels.shape, dtype=torch.long
        )
        inputs[indices_random] = random_words[indices_random]

        return inputs, labels


class LongformerMLMCollator(SelectiveMLMCollator):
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
        single="[CLS] $A [SEP]",  # automatically puts CLS and SEP tokens around each sequence, and handles truncation if needed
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


# Model shouldn't try to predict minutes, state, event or inventory tokens, so we will exclude those from masking in MLM objective
def get_non_maskable_token_ids(tokenizer, grammar_config):
    non_maskable_tokens = get_non_maskable_tokens(grammar_config)

    vocab = tokenizer.get_vocab()
    return {vocab[tok] for tok in non_maskable_tokens if tok in vocab}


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

    match_ids = df["match_id"].unique()

    # Split by match_id to prevent data leakage
    train_match_ids, eval_match_ids = train_test_split(
        match_ids, test_size=test_size, random_state=seed
    )
    train_match_ids_set = set(train_match_ids)
    eval_match_ids_set = set(eval_match_ids)

    train_df = df[df["match_id"].isin(train_match_ids_set)].reset_index(drop=True)
    eval_df = df[df["match_id"].isin(eval_match_ids_set)].reset_index(drop=True)

    def tok_fn(batch):
        return tokenizer(
            batch[text_col],
            truncation=True,  # sequences longer than max_length will be truncated, but shorter ones won't be padded (padding done in collator)
            max_length=max_length,
            padding=False,  # dynamic padding in collator (collator will pad to max length in batch, max length will differ per batch, but will never exceed max_length for any batch)
            add_special_tokens=True,
            return_attention_mask=True,  # attention mask 1/0 for real tokens vs padding, needed for attention mechanisms to ignore padded tokens
        )

    train_ds = Dataset.from_pandas(train_df[[text_col]], preserve_index=False)
    eval_ds = Dataset.from_pandas(eval_df[[text_col]], preserve_index=False)

    train_tokenized = train_ds.map(
        tok_fn, batched=True, remove_columns=[text_col], desc="Tokenizing train"
    )
    eval_tokenized = eval_ds.map(
        tok_fn, batched=True, remove_columns=[text_col], desc="Tokenizing eval"
    )

    return train_tokenized, eval_tokenized


# -------------------------
# Collation
# -------------------------
def build_collator(cfg: ExperimentConfig, tokenizer: PreTrainedTokenizerFast):
    non_maskable_ids = get_non_maskable_token_ids(
        tokenizer, get_grammar_config(cfg.data.grammar_version)
    )
    model_type = cfg.model.model_type
    if model_type == "longformer":
        attention_window = cfg.model.attention_window
        if attention_window is None:
            raise ValueError("attention_window is required for longformer")
        if len(attention_window) != cfg.model.num_hidden_layers:
            raise ValueError(
                f"attention_window length {len(attention_window)} != num_hidden_layers {cfg.model.num_hidden_layers}"
            )
        return LongformerMLMCollator(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.pretrain.mlm_probability,
            pad_to_multiple_of=attention_window[
                0
            ],  # keep padding aligned with Longformer window
            max_allowed_len=cfg.pretrain.max_length,
            non_maskable_ids=non_maskable_ids,
        )

    if model_type == "bert":
        return SelectiveMLMCollator(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=cfg.pretrain.mlm_probability,
            non_maskable_ids=non_maskable_ids,
        )

    raise ValueError(f"Unsupported model_type: {cfg.model.model_type}")


# -------------------------
# Create Model with Pretraining Config
# -------------------------
def create_model(cfg: ExperimentConfig, tokenizer: PreTrainedTokenizerFast):
    m = cfg.model
    model_type = m.model_type
    intermediate = m.hidden_size * 4

    if model_type == "longformer":
        # Longformer (RoBERTa-style positions) needs extra slots beyond sequence length.
        max_pos = (
            cfg.pretrain.max_length + max(cfg.model.attention_window) + 2
        )  # +2 for [CLS] and [SEP]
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
        attention_window = m.attention_window
        if attention_window is None:
            raise ValueError("attention_window is required for longformer")
        if len(attention_window) != m.num_hidden_layers:
            raise ValueError(
                f"attention_window length {len(attention_window)} != num_hidden_layers {m.num_hidden_layers}"
            )
        config = LongformerConfig(
            **base_kwargs,
            attention_probs_dropout_prob=attention_dropout,
            attention_window=attention_window,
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
    training_args: TrainingArguments,
    compute_metrics: Optional[Callable] = None,
    resume_from_checkpoint: Optional[str] = None,
):
    trainer = FileLoggingTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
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
def run_one_experiment(
    cfg: ExperimentConfig,
    training_args: TrainingArguments,
    resume_from_checkpoint: Optional[str] = None,
) -> Trainer:
    con = duckdb.connect(database=cfg.data.db_path)
    query = f"""
            SELECT match_id, participant_id, {cfg.data.text_col}
            FROM {cfg.data.table}
            WHERE grammar_version = ?
            """
    df = con.execute(query, [cfg.data.grammar_version]).df()
    logger.info(
        "Loaded %d rows with grammar_version=%s", len(df), cfg.data.grammar_version
    )

    vocab_name = f"vocab_{cfg.data.grammar_version}"
    tok = build_tokenizer(vocab_name=vocab_name)
    logger.info("Word-level tokenization is completed with vocab: %s", vocab_name)

    train_ds, eval_ds = build_tokenized_datasets(
        df=df,
        text_col=cfg.data.text_col,
        tokenizer=tok,
        max_length=cfg.pretrain.max_length,
        test_size=cfg.data.test_size,
        seed=cfg.data.seed,
    )
    logger.info(f"max seq length for tokenized dataset: {cfg.pretrain.max_length}")
    logger.info(
        f"Tokenized dataset sample sizes: train={len(train_ds)}, eval={len(eval_ds)}"
    )

    model = create_model(cfg, tok)
    collator = build_collator(cfg, tok)

    logger.info(f"Model config arguments: {model.config}")
    logger.info(
        "Collator: %s | mlm_prob=%.2f | pad_multiple=%s",
        type(collator).__name__,
        cfg.pretrain.mlm_probability,
        getattr(collator, "pad_to_multiple_of", None),
    )

    trainer = train_with_configuration(
        model=model,
        collator=collator,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        test_dataset=None,
        training_args=training_args,
        resume_from_checkpoint=resume_from_checkpoint,
        compute_metrics=compute_metrics,
    )

    con.close()

    return trainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        required=True,
        help="Config name inside ./configs (e.g. model or model.yaml)",
    )
    args = p.parse_args()

    cfg = load_config(args.config)

    cuda_enabled = torch.cuda.is_available()
    train_cfg = asdict(cfg.train)
    resume_from_checkpoint = train_cfg.pop("resume_from_checkpoint")

    # Normalize step values from YAML (e.g. "30" -> 30, "None" -> None).
    for step_key in ("logging_steps", "eval_steps", "save_steps"):
        step_value = train_cfg.get(step_key)
        if isinstance(step_value, str):
            normalized = step_value.strip().lower()
            if normalized in {"none", "null", ""}:
                train_cfg[step_key] = None
            else:
                train_cfg[step_key] = int(step_value)

    train_cfg["report_to"] = "none"  # Disable all reporting (including TensorBoard)
    train_cfg["seed"] = cfg.data.seed
    train_cfg["save_strategy"] = train_cfg["eval_strategy"]

    if train_cfg["eval_strategy"] == "steps" and train_cfg.get("eval_steps") is None:
        raise ValueError("`eval_steps` must be set when `eval_strategy` is 'steps'.")

    train_cfg["fp16"] = train_cfg["fp16"] and cuda_enabled
    train_cfg["dataloader_num_workers"] = 4 if cuda_enabled else 0
    train_cfg["dataloader_pin_memory"] = cuda_enabled
    training_args = TrainingArguments(**train_cfg)

    # Create a timestamp for this experiment run
    timestamp = time.strftime("%Y.%m.%d_%H-%M-%S", time.localtime())

    # Single log file for all text logs
    config_name = args.config.replace(".yaml", "").replace(".yml", "")
    log_filename = f"experiments/training_logs/{config_name}_{timestamp}.log"

    # Ensure parent directory exists
    os.makedirs("experiments/training_logs", exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(log_filename, mode="w"),
        ],
    )

    logger.info("=" * 80)
    logger.info(f"Starting experiment: {args.config}")
    logger.info(f"Timestamp: {timestamp}")
    logger.info("=" * 80)
    logger.info("Input data configuration:\n%s", json.dumps(asdict(cfg.data), indent=2))

    _log_device_info()

    run_one_experiment(cfg, training_args, resume_from_checkpoint)

    logger.info("=" * 80)
    logger.info("Experiment completed successfully!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
