# Language Modeling Guide

This document reflects the current implementation in:

- `pipelines/run_experiment.py`
- `src/champion2vec/experiment_config.py`
- `experiments/configs/*.yaml`

## Overview

Champion2Vec trains masked language models (BERT or Longformer) from scratch on per-player event text.

Pipeline:

```text
events (DuckDB table) -> player_text (DuckDB table) -> tokenization -> MLM pre-training
```

## Experiment Config Schema

Each experiment config file under `experiments/configs/` must contain 4 sections:

```yaml
data:
pretrain:
model:
train:
```

Important: there is no separate `tokenizer:` section in current code.

## 1) Data (`data`)

Controls where training text is read from.

| Field | Description |
|---|---|
| `db_path` | DuckDB file path |
| `table` | table name (`player_text`) |
| `text_col` | text column (`text`) |
| `test_size` | validation split ratio |
| `seed` | split and training seed |

Example:

```yaml
data:
  db_path: data/test_region_americas_all_rows.duckdb
  table: player_text
  text_col: text
  test_size: 0.1
  seed: 42
```

## 2) Pre-training Inputs (`pretrain`)

Controls vocabulary selection and masking behavior.

| Field | Description |
|---|---|
| `vocab` | vocab file stem in `artifacts/` |
| `max_length` | max sequence length before collator padding |
| `mlm_probability` | masking probability (typically `0.15`) |

Example:

```yaml
pretrain:
  vocab: vocab_v0_full_state_inventory
  max_length: 1024
  mlm_probability: 0.15
```

The script loads vocab from:

```text
artifacts/<pretrain.vocab>.json
```

## 3) Config (`create model`)

Model is initialized from scratch.

| Field | Description |
|---|---|
| `model_type` |  `bert` or `longformer`. |
| `num_hidden_layers` | Sets the number of transformer encoder layers in the HF config. |
| `hidden_size` | Sets the embedding/hidden dimension |
| `num_attention_heads` | Sets the number of attention heads per transformer layer. |
| `intermediate_size` | FFN size and it is computed as `hidden_size * 4` in code. |
| `max_position_embeddings` | Sets positional capacity, and `null` defaults to `pretrain.max_length` (BERT) or `pretrain.max_length + 2` (Longformer). |
| `hidden_dropout_prob` | Sets hidden-state dropout for both BERT and Longformer configs. |
| `attention_probs_dropout_prob` | Sets attention-probability dropout for the Longformer path only. |
| `attention_window` | Provides the Longformer local attention window list (one value per layer). |


## 4) Training (`train`)

Forwarded to Hugging Face `TrainingArguments` plus resume control.

| Field | Description |
|---|---|
| `output_dir` | Sets the directory where checkpoints, logs, and the final model are written. |
| `overwrite_output_dir` | Allows reusing `output_dir` by overwriting existing contents when set to `true`. |
| `num_train_epochs` | Sets the total number of full passes over the training dataset. |
| `per_device_train_batch_size` | Sets training batch size per device before gradient accumulation. |
| `per_device_eval_batch_size` | Sets evaluation batch size per device during validation steps. |
| `gradient_accumulation_steps` | Accumulates gradients across this many steps before each optimizer update. |
| `learning_rate` | Sets the base optimizer learning rate for training updates. |
| `weight_decay` | Sets L2-style regularization applied to optimizer parameter groups. |
| `lr_scheduler_type` | Selects the learning-rate schedule strategy in `TrainingArguments`. |
| `logging_steps` | Logs trainer metrics every N update steps. |
| `eval_strategy` | Controls evaluation cadence (`steps` or `epoch`). |
| `eval_steps` | Sets evaluation interval in steps when `eval_strategy` is `steps`. |
| `save_steps` | Sets checkpoint save interval in steps. |
| `fp16` | Enables mixed precision only when CUDA is available (`fp16 and torch.cuda.is_available()`). |
| `load_best_model_at_end` | Reloads the best checkpoint at the end using the selected metric. |
| `metric_for_best_model` | Names the metric used to decide which checkpoint is best. |
| `resume_from_checkpoint` | Passes a checkpoint path (or `null`) to `trainer.train(...)` resume logic. |
| `group_by_length` | Groups samples of similar token length to reduce padding waste per batch. |

## Tokenization Explained

The training pipeline uses two functions:

```python
build_tokenizer(vocab_name: str) -> PreTrainedTokenizerFast
```

Purpose:

- loads vocabulary JSON from `artifacts/<vocab_name>.json`
- builds a WordLevel tokenizer with whitespace pre-tokenization
- sets special token processing: `[CLS] <text> [SEP]`
- returns a Hugging Face `PreTrainedTokenizerFast`

Input:

- `vocab_name`: vocab file stem (without `.json`)

Example:

```python
tok = build_tokenizer("vocab_v0_full_state_inventory")
```

```python
build_tokenized_datasets(df, text_col, tokenizer, max_length, test_size, seed) 
```

Purpose:

- normalizes text rows
- tokenizes all rows with the tokenizer
- creates a train/eval split
- returns `(train_dataset, eval_dataset)`

Inputs:

- `df`: pandas DataFrame containing text data
- `text_col`: column name containing text sequences (usually `"text"`)
- `tokenizer`: `PreTrainedTokenizerFast` from `build_tokenizer`
- `max_length`: truncation limit for each sequence
- `test_size`: eval split ratio (for example `0.1`)
- `seed`: random seed for reproducible split


Tokenizer call arguments used inside `tok_fn(batch)`:

- `truncation=True`: sequences longer than `max_length` are cut; shorter sequences stay as-is.
- `max_length=max_length`: defines the truncation ceiling from config (`pretrain.max_length`).
- `padding=False`: no padding at tokenization time. Padding is done later by the data collator per batch (dynamic padding), so different batches can have different padded lengths.
- `add_special_tokens=True`: automatically adds `[CLS]` and `[SEP]` to each sequence.
- `return_attention_mask=True`: returns attention masks (`1` for real tokens, `0` for padding after collator padding).

Important note on dynamic padding:

- because padding is per batch in the collator, padded sequence length can differ batch to batch
- tokenization itself never pads to a fixed global length
- truncation still guarantees tokenized sequences do not exceed `max_length` before collation

## Config Parameters Explained

- `max_position_embeddings`: Maximum total sequence length the model can index with positional embeddings.
- `hidden_size`: Width of token representations used across embeddings and transformer layers.
- `num_hidden_layers`: Number of stacked transformer encoder blocks in the model.
- `num_attention_heads`: Number of attention heads per layer, and it must evenly divide `hidden_size`.
- `intermediate_size`: FFN dimension in each transformer block, typically  4*`hidden_size`.
- `hidden_dropout_prob`: Dropout rate applied to hidden states for regularization during training.

Longformer requirement:

- `attention_window` must be a list whose length exactly matches `num_hidden_layers` or a `ValueError` is raised.
- `attention_window[0]` is also used by the Longformer collator as `pad_to_multiple_of` for batch padding alignment.
- Longformer config maps tokenizer special tokens via `bos_token_id=CLS` and `eos_token_id=SEP`.

## Running an Experiment

```bash
uv run pipelines/run_experiment.py --config bert_small.yaml
```

Config path resolution:

```text
experiments/configs/<config_file_name>
```

## Quick Troubleshooting

1. `FileNotFoundError: Vocab file not found`
   - Ensure `artifacts/<pretrain.vocab>.json` exists.

2. DuckDB path/table/column errors
   - Verify `data.db_path`, `data.table`, `data.text_col`.

3. Longformer attention window mismatch
   - Ensure `len(attention_window) == num_hidden_layers`.

4. `fp16` not active
   - `fp16` is automatically disabled when CUDA is unavailable.
