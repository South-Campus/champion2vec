from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Literal, Optional, Any, Dict
from pathlib import Path
import os
import yaml
import numpy as np
from sklearn.metrics import accuracy_score
import torch


ModelType = Literal["longformer", "bert"]
TokenizerType = Literal["wordlevel", "bpe", "wordpiece"]

@dataclass
class DataConfig:
    db_path: str
    table: str 
    text_col: str 
    test_size: float 
    seed: int = 42

@dataclass
class TokenizerConfig:
    kind: TokenizerType
    min_frequency: int
    save_dir: str 

@dataclass
class PretrainConfig:
    max_length: int     
    chunk_long_sequences: bool 
    mlm_probability: float 

@dataclass
class ModelConfig:
    model_type: ModelType
    vocab_size: int
    max_position_embeddings: int
    num_hidden_layers: int
    num_attention_heads: int
    hidden_dropout_prob: float 
    attention_probs_dropout_prob: float
    hidden_size: int
    intermediate_size: Optional[int] 

    # Longformer-only 
    attention_window: list[int]

@dataclass
class TrainConfig:
    output_dir: str # where to save model artifacts ex. "./artifacts/longformer_pretraining"

    num_train_epochs: int 
    per_device_train_batch_size: int 
    per_device_eval_batch_size: int 
    gradient_accumulation_steps: int 

    learning_rate: float 
    weight_decay: float 
    lr_scheduler_type: str 
    warmup_steps: int 
    
    logging_steps: int 
    eval_strategy: str
    eval_steps: int 
    save_steps: int 

    fp16: bool     
    metric_for_best_model: str
    group_by_length: bool = True
    load_best_model_at_end: bool = True
    overwrite_output_dir: bool = False
    resume_from_checkpoint: Optional[str] = None

@dataclass
class ExperimentConfig:
    data: DataConfig
    tokenizer: TokenizerConfig
    pretrain: PretrainConfig
    model: ModelConfig
    train: TrainConfig

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

def load_config(filename: str) -> ExperimentConfig:

    config_path = os.path.join("experiments/configs", filename)
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # Build nested dataclasses
    data = DataConfig(**raw["data"])
    tokenizer = TokenizerConfig(**raw["tokenizer"])
    pretrain = PretrainConfig(**raw["pretrain"])
    model = ModelConfig(**raw["model"])
    train = TrainConfig(**raw["train"])

    return ExperimentConfig(
        data=data,
        tokenizer=tokenizer,
        pretrain=pretrain,
        model=model,
        train=train,        
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # For masked LM, ignore -100 labels
    predictions = np.argmax(logits, axis=-1)
    mask = labels != -100

    # Accuracy
    acc = accuracy_score(labels[mask].flatten(), predictions[mask].flatten())

    # Cross-entropy loss
    ce_loss = torch.nn.functional.cross_entropy(
        torch.tensor(logits[mask]), torch.tensor(labels[mask]), reduction='mean'
    ).item()

    # Perplexity
    perplexity = np.exp(ce_loss)

    return {
        "accuracy": acc,
        "cross_entropy": ce_loss,
        "perplexity": perplexity,
    }