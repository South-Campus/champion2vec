# Modeling Guide

This document explains how modeling works in champion2vec and how to configure different experiments.

## Overview

Champion2Vec uses **Masked Language Modeling (MLM)** to learn champion representations from game event sequences. The pipeline has three stages:

```
Raw Events → Text Sequences → Tokenization → MLM Pre-training → Embeddings
```

1. **Events → Text**: Game events (kills, items, wards, monsters, etc.) are converted into structured text sequences per champion per match
2. **Tokenization**: Text sequences are tokenized into model-ready input IDs
3. **Pre-training**: A transformer model is trained to reconstruct randomly masked tokens
4. **Embeddings**: Hidden states are extracted as champion representations for downstream analysis

---

## Configuration Structure

Each experiment is defined by a single YAML file in `experiments/configs/`. A config has five sections:

```yaml
data:        # What data to use
tokenizer:   # How to tokenize
pretrain:    # MLM-specific settings
model:       # Model architecture
train:       # Training hyperparameters
```

---

## 1. Data (`data`)

Controls which dataset and split to use.

| Field       | Description                          | Example                                                    |
|-------------|--------------------------------------|------------------------------------------------------------|
| `db_path`   | Path to processed DuckDB database    | `data/processed_test_region_americas_all_cols_all_rows.duckdb` |
| `table`     | Table name inside the database       | `player_text`                                              |
| `text_col`  | Column containing text sequences     | `text`                                                     |
| `test_size` | Fraction of data reserved for eval   | `0.1`                                                      |
| `seed`      | Random seed for reproducibility      | `42`                                                       |

### Changing the dataset

To use a different dataset, first run the preprocessing pipeline to generate a new DuckDB file, then update `db_path`:

```yaml
data:
  db_path: data/processed_full_dataset.duckdb
  table: player_text
  text_col: text
  test_size: 0.1
  seed: 42
```

---

## 2. Tokenizer (`tokenizer`)

Controls how text sequences are converted into token IDs.

| Field           | Description                                      | Example                      |
|-----------------|--------------------------------------------------|------------------------------|
| `kind`          | Tokenization algorithm                           | `wordlevel`                  |
| `min_frequency` | Minimum token count to be included in vocabulary | `1`                          |
| `save_dir`      | Directory to save/load the trained tokenizer     | `./artifacts/tokenizer_wordlevel` |

### Tokenizer types

| Type         | Description                                              | Best for                          |
|--------------|----------------------------------------------------------|-----------------------------------|
| `wordlevel`  | Each whitespace-separated token maps to one ID           | Domain-specific closed vocabularies (✅ this project) |
| `wordpiece`  | Splits unknown words into known subword units            | Natural language with open vocabulary |
| `bpe`        | Byte-Pair Encoding, merges frequent character pairs      | Natural language, code            |

### Why WordLevel?

This project uses a **closed vocabulary** of game events (e.g., `CHAMPION_KILL`, `ITEM_PURCHASED`, `BOT_LANE`, `Jinx`). Each token is already the smallest meaningful unit. Subword tokenizers (WordPiece, BPE) would split these into meaningless fragments.

### Important note on tokenizer changes

Since this is **pre-training from scratch**, you are free to change the tokenizer type. If you were **fine-tuning** an existing pre-trained model (e.g., `bert-base-uncased`), you would be locked into that model's tokenizer because the embedding layer was trained with its specific vocabulary.

---

## 3. Pre-training (`pretrain`)

Controls MLM-specific data preparation.

| Field                  | Description                                           | Example  |
|------------------------|-------------------------------------------------------|----------|
| `max_length`           | Maximum sequence length (in tokens)                   | `1024`   |
| `chunk_long_sequences` | Whether to split long sequences into multiple chunks  | `true`   |
| `mlm_probability`      | Fraction of tokens to mask during training            | `0.15`   |

### Sequence length considerations

| `max_length` | Pros                                  | Cons                                  |
|--------------|---------------------------------------|---------------------------------------|
| `512`        | Faster training, less memory          | May truncate long match timelines     |
| `1024`       | Captures most match timelines         | Moderate memory usage                 |
| `2048+`      | Full timeline coverage                | High memory, needs Longformer         |

> **Note**: `max_position_embeddings` in the model section must be ≥ `max_length + 2` (for special tokens `[CLS]` and `[SEP]`).

### MLM probability

The standard value is `0.15` (15% of tokens masked), following the original BERT paper. Of those:
- 80% are replaced with `[MASK]`
- 10% are replaced with a random token
- 10% are kept unchanged

---

## 4. Model (`model`)

Controls the transformer architecture.

| Field                          | Description                                            | Example              |
|--------------------------------|--------------------------------------------------------|----------------------|
| `model_type`                   | Transformer architecture                               | `longformer`, `bert` |
| `vocab_size`                   | Vocabulary size (`null` = auto from tokenizer)         | `null`               |
| `max_position_embeddings`      | Maximum positions the model can handle                 | `1026`               |
| `hidden_size`                  | Dimension of hidden representations                    | `128`                |
| `num_hidden_layers`            | Number of transformer layers                           | `2`                  |
| `num_attention_heads`          | Number of attention heads per layer                    | `2`                  |
| `intermediate_size`            | Feed-forward layer dimension (`null` = 4×hidden)       | `null`               |
| `hidden_dropout_prob`          | Dropout on hidden states                               | `0.1`                |
| `attention_probs_dropout_prob` | Dropout on attention weights                           | `0.1`                |
| `attention_window`             | Sliding window size per layer (Longformer only)        | `[512, 512]`         |

### Model types

| Type         | Max Length | Attention                     | Use when                                      |
|--------------|-----------|-------------------------------|-----------------------------------------------|
| `bert`       | 512       | Full quadratic                | Short sequences, faster training              |
| `longformer` | 4096+     | Sliding window + global       | Long sequences (full match timelines)         |

### Scaling the model

**Small** (fast experimentation):
```yaml
model:
  hidden_size: 128
  num_hidden_layers: 2
  num_attention_heads: 2
```

**Medium** (better representations):
```yaml
model:
  hidden_size: 256
  num_hidden_layers: 4
  num_attention_heads: 4
```

**Large** (best quality, slow):
```yaml
model:
  hidden_size: 512
  num_hidden_layers: 6
  num_attention_heads: 8
```

> **Constraint**: `hidden_size` must be divisible by `num_attention_heads`.

### Attention window (Longformer only)

The `attention_window` list must have one entry per layer. Each value defines the local sliding window size for that layer:

```yaml
# 4-layer Longformer with increasing window sizes
num_hidden_layers: 4
attention_window: [256, 256, 512, 512]
```

---

## 5. Training (`train`)

Controls the training loop (passed to HuggingFace `TrainingArguments`).

| Field                         | Description                                                          | Example                                    |
|-------------------------------|----------------------------------------------------------------------|--------------------------------------------|
| `output_dir`                  | Where to save checkpoints and final model                            | `./artifacts/longformer_small/pretraining` |
| `overwrite_output_dir`        | Overwrite existing output directory                                  | `false`                                    |
| `num_train_epochs`            | Number of training epochs                                            | `3`                                        |
| `per_device_train_batch_size` | Batch size per GPU for training                                      | `4`                                        |
| `per_device_eval_batch_size`  | Batch size per GPU for evaluation                                    | `4`                                        |
| `gradient_accumulation_steps` | Accumulate gradients over N steps (effective batch = batch_size × N) | `4`                                        |
| `learning_rate`               | Peak learning rate                                                   | `2e-5`                                     |
| `weight_decay`                | L2 regularization                                                    | `0.01`                                     |
| `lr_scheduler_type`           | Learning rate schedule                                               | `constant`, `linear`, `cosine`             |
| `warmup_steps`                | Steps for LR warmup                                                  | `0`                                        |
| `logging_steps`               | Log metrics every N steps                                            | `50`                                       |
| `eval_steps`                  | Run evaluation every N steps                                         | `50`                                       |
| `save_steps`                  | Save checkpoint every N steps                                        | `50`                                       |
| `fp16`                        | Use mixed precision training                                         | `true`                                     |
| `eval_strategy`               | When to evaluate (`steps` or `epoch`)                                | `steps`                                    |
| `load_best_model_at_end`      | Load best checkpoint after training                                  | `true`                                     |
| `metric_for_best_model`       | Metric to determine best model                                      | `eval_loss`                                |
| `resume_from_checkpoint`      | Path to resume from (`null` = start fresh)                           | `null`                                     |
| `group_by_length`             | Group similar-length sequences to reduce padding                     | `true`                                     |

---

## Example: Creating a New Experiment

### Step 1: Copy an existing config

```bash
cp experiments/configs/longformer_small.yaml experiments/configs/longformer_medium.yaml
```

### Step 2: Modify the config

```yaml
# filepath: experiments/configs/longformer_medium.yaml
data:
  db_path: data/processed_full_dataset.duckdb
  table: player_text
  text_col: text
  test_size: 0.1
  seed: 42

tokenizer:
  kind: wordlevel
  min_frequency: 2          # filter rare tokens
  save_dir: ./artifacts/tokenizer_wordlevel_minfreq2

pretrain:
  max_length: 2048          # longer sequences
  chunk_long_sequences: true
  mlm_probability: 0.15

model:
  model_type: longformer
  vocab_size: null
  max_position_embeddings: 2050
  hidden_size: 256          # wider
  num_hidden_layers: 4      # deeper
  num_attention_heads: 4
  intermediate_size: null
  hidden_dropout_prob: 0.1
  attention_probs_dropout_prob: 0.1
  attention_window:
    - 256
    - 256
    - 512
    - 512

train:
  output_dir: ./artifacts/longformer_medium_len2048/pretraining
  overwrite_output_dir: false
  num_train_epochs: 5
  per_device_train_batch_size: 2    # smaller batch for longer sequences
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 8    # compensate with more accumulation
  learning_rate: 0.00005
  weight_decay: 0.01
  lr_scheduler_type: cosine
  warmup_steps: 100
  logging_steps: 100
  eval_steps: 100
  save_steps: 100
  fp16: true
  eval_strategy: steps
  load_best_model_at_end: true
  metric_for_best_model: eval_loss
  resume_from_checkpoint: null
  group_by_length: true
```

### Step 3: Run the experiment

```bash
uv run pipelines/run_experiment.py --config longformer_medium.yaml
```

---

## Quick Reference: What to Change

| Goal                          | Section     | Fields to modify                                          |
|-------------------------------|-------------|-----------------------------------------------------------|
| Use different data            | `data`      | `db_path`                                                 |
| Filter rare tokens            | `tokenizer` | `min_frequency`                                           |
| Handle longer sequences       | `pretrain`  | `max_length`; also update `model.max_position_embeddings` |
| Switch model architecture     | `model`     | `model_type`, `attention_window`                          |
| Make model bigger/smaller     | `model`     | `hidden_size`, `num_hidden_layers`, `num_attention_heads` |
| Train longer                  | `train`     | `num_train_epochs`                                        |
| Reduce memory usage           | `train`     | `per_device_train_batch_size`, `fp16`                     |
| Increase effective batch size | `train`     | `gradient_accumulation_steps`                             |
| Use learning rate schedule    | `train`     | `lr_scheduler_type`, `warmup_steps`                       |
| Resume interrupted training   | `train`     | `resume_from_checkpoint`                                  |