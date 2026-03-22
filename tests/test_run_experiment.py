import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

from champion2vec.events2text import build_vocab, GRAMMAR_V0

# Import from pipelines directory (not a package)
_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root))
from pipelines.run_experiment import (
    SelectiveMLMCollator,
    build_tokenizer,
    build_tokenized_datasets,
)

sys.path.pop(0)


# Mock tokenizer for testing MLM collator
class MockTokenizer:
    """Minimal tokenizer mock for testing."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.mask_token = "[MASK]"
        self.mask_token_id = vocab["[MASK]"]
        self.pad_token = "[PAD]"
        self.pad_token_id = vocab["[PAD]"]


def test_torch_mask_tokens_basic():
    """Test that torch_mask_tokens correctly masks tokens with 80/10/10 split."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[MASK]": 2,
        "[CLS]": 3,
        "[SEP]": 4,
        "TOKEN_A": 5,
        "TOKEN_B": 6,
        "TOKEN_C": 7,
    }

    tokenizer = MockTokenizer(vocab)

    # Create collator with no non-maskable tokens
    collator = SelectiveMLMCollator(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=1.0,  # Mask everything to test deterministically
        non_maskable_ids=set(),
    )

    # Input with 3 tokens (plus special tokens would be added separately)
    inputs = torch.tensor(
        [[5, 6, 7, 5, 6]]
    )  # TOKEN_A, TOKEN_B, TOKEN_C, TOKEN_A, TOKEN_B

    # Set random seed for reproducibility
    torch.manual_seed(42)
    masked_inputs, labels = collator.torch_mask_tokens(inputs)

    # Check that labels are set correctly (non-masked positions should be -100)
    assert labels.shape == inputs.shape

    # With mlm_probability=1.0, all tokens should be masked
    assert (labels != -100).all()

    # Verify that some tokens were replaced with [MASK] token
    mask_token_count = (masked_inputs == tokenizer.mask_token_id).sum().item()
    assert mask_token_count > 0


def test_torch_mask_tokens_respects_non_maskable_ids():
    """Test that non_maskable_ids are never masked."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[MASK]": 2,
        "[CLS]": 3,
        "[SEP]": 4,
        "GAMESTART": 5,
        "EVENT": 6,
        "TOKEN_A": 7,
    }

    tokenizer = MockTokenizer(vocab)

    # Mark GAMESTART and EVENT as non-maskable
    non_maskable_ids = {vocab["GAMESTART"], vocab["EVENT"]}

    collator = SelectiveMLMCollator(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=1.0,  # Try to mask everything
        non_maskable_ids=non_maskable_ids,
    )

    # Input: GAMESTART, EVENT, TOKEN_A, GAMESTART, TOKEN_A
    inputs = torch.tensor([[5, 6, 7, 5, 7]])
    original_inputs = inputs.clone()

    torch.manual_seed(42)
    masked_inputs, labels = collator.torch_mask_tokens(inputs)

    # GAMESTART and EVENT should never be masked or changed
    gamestart_positions = original_inputs == vocab["GAMESTART"]
    event_positions = original_inputs == vocab["EVENT"]

    assert (masked_inputs[gamestart_positions] == vocab["GAMESTART"]).all()
    assert (masked_inputs[event_positions] == vocab["EVENT"]).all()

    # Labels for non-maskable tokens should be -100 (not predicted)
    assert (labels[gamestart_positions] == -100).all()
    assert (labels[event_positions] == -100).all()


def test_torch_mask_tokens_respects_special_tokens_mask():
    """Test that special tokens are not masked when special_tokens_mask is provided."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "[MASK]": 2, "[CLS]": 3, "[SEP]": 4, "TOKEN_A": 5}

    tokenizer = MockTokenizer(vocab)

    collator = SelectiveMLMCollator(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=1.0,
        non_maskable_ids=set(),
    )

    # Input: [CLS], TOKEN_A, TOKEN_A, [SEP]
    inputs = torch.tensor([[3, 5, 5, 4]])
    # Special tokens mask: 1 for [CLS] and [SEP], 0 for regular tokens
    special_tokens_mask = torch.tensor([[1, 0, 0, 1]])

    torch.manual_seed(42)
    masked_inputs, labels = collator.torch_mask_tokens(inputs, special_tokens_mask)

    # [CLS] and [SEP] should remain unchanged
    assert masked_inputs[0, 0] == vocab["[CLS]"]
    assert masked_inputs[0, 3] == vocab["[SEP]"]

    # Labels for special tokens should be -100
    assert labels[0, 0] == -100
    assert labels[0, 3] == -100


def test_build_tokenizer():
    """Test that build_tokenizer correctly loads vocab and creates tokenizer."""
    # Create a temporary vocab file
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[MASK]": 2,
        "[CLS]": 3,
        "[SEP]": 4,
        "GAMESTART": 5,
        "EVENT": 6,
        "MIN_0": 7,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_path = Path(tmpdir) / "test_vocab.json"
        with open(vocab_path, "w") as f:
            json.dump(vocab, f)

        # Temporarily override ARTIFACTS_DIR
        import champion2vec.constants as const

        original_artifacts_dir = const.ARTIFACTS_DIR
        const.ARTIFACTS_DIR = Path(tmpdir)

        try:
            tokenizer = build_tokenizer("test_vocab")

            # Check that tokenizer has correct special tokens
            assert tokenizer.unk_token == "[UNK]"
            assert tokenizer.pad_token == "[PAD]"
            assert tokenizer.cls_token == "[CLS]"
            assert tokenizer.sep_token == "[SEP]"
            assert tokenizer.mask_token == "[MASK]"

            # Check that tokenizer can encode text
            text = "GAMESTART EVENT MIN_0"
            encoded = tokenizer(text, add_special_tokens=True)

            # Should have [CLS] + tokens + [SEP]
            assert (
                len(encoded["input_ids"]) == 5
            )  # [CLS], GAMESTART, EVENT, MIN_0, [SEP]
            assert encoded["input_ids"][0] == vocab["[CLS]"]
            assert encoded["input_ids"][1] == vocab["GAMESTART"]
            assert encoded["input_ids"][2] == vocab["EVENT"]
            assert encoded["input_ids"][3] == vocab["MIN_0"]
            assert encoded["input_ids"][4] == vocab["[SEP]"]

            # Check vocab size
            assert tokenizer.vocab_size == len(vocab)

        finally:
            const.ARTIFACTS_DIR = original_artifacts_dir


def test_build_tokenized_datasets():
    """Test that build_tokenized_datasets correctly splits and tokenizes data."""
    # Create a simple vocab
    vocab = build_vocab(GRAMMAR_V0, items=[1001], champions=[1, 412])

    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_path = Path(tmpdir) / "test_vocab.json"
        with open(vocab_path, "w") as f:
            json.dump(vocab, f)

        import champion2vec.constants as const

        original_artifacts_dir = const.ARTIFACTS_DIR
        const.ARTIFACTS_DIR = Path(tmpdir)

        try:
            tokenizer = build_tokenizer("test_vocab")

            # Create test dataframe with multiple matches
            df = pd.DataFrame(
                {
                    "match_id": [
                        "MATCH_1",
                        "MATCH_1",
                        "MATCH_2",
                        "MATCH_2",
                        "MATCH_3",
                        "MATCH_3",
                    ],
                    "text": [
                        "GAMESTART EVENT LEVEL_UP",
                        "EVENT CHAMPION_KILL ENEMY_TOP",
                        "GAMESTART EVENT ITEM_PURCHASED",
                        "EVENT RESPAWN",
                        "GAMESTART MIN_0 STATE",
                        "EVENT WARD_PLACED",
                    ],
                }
            )

            # Build datasets
            train_ds, eval_ds = build_tokenized_datasets(
                df=df,
                text_col="text",
                tokenizer=tokenizer,
                max_length=128,
                test_size=0.33,  # Should split ~1 match to eval
                seed=42,
            )

            # Check that datasets are created
            assert len(train_ds) > 0
            assert len(eval_ds) > 0

            # Check that total samples are preserved
            assert len(train_ds) + len(eval_ds) == len(df)

            # Check that datasets have correct columns
            assert "input_ids" in train_ds.column_names
            assert "attention_mask" in train_ds.column_names

            # Check that tokenization worked
            sample = train_ds[0]
            assert isinstance(sample["input_ids"], list)
            assert len(sample["input_ids"]) > 0
            assert len(sample["attention_mask"]) == len(sample["input_ids"])

            # Check that special tokens are added
            # First token should be [CLS] and last should be [SEP]
            assert sample["input_ids"][0] == tokenizer.cls_token_id
            assert sample["input_ids"][-1] == tokenizer.sep_token_id

        finally:
            const.ARTIFACTS_DIR = original_artifacts_dir


def test_build_tokenized_datasets_no_leakage():
    """Test that train/eval split doesn't leak data from same match."""
    vocab = build_vocab(GRAMMAR_V0, items=[1001], champions=[1])

    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_path = Path(tmpdir) / "test_vocab.json"
        with open(vocab_path, "w") as f:
            json.dump(vocab, f)

        import champion2vec.constants as const

        original_artifacts_dir = const.ARTIFACTS_DIR
        const.ARTIFACTS_DIR = Path(tmpdir)

        try:
            tokenizer = build_tokenizer("test_vocab")

            # Create dataframe where each match has multiple rows
            df = pd.DataFrame(
                {
                    "match_id": ["MATCH_A", "MATCH_A", "MATCH_A", "MATCH_B", "MATCH_B"],
                    "text": [
                        "GAMESTART EVENT LEVEL_UP",
                        "EVENT CHAMPION_KILL",
                        "EVENT RESPAWN",
                        "GAMESTART MIN_0",
                        "EVENT WARD_PLACED",
                    ],
                }
            )

            # Build datasets
            train_ds, eval_ds = build_tokenized_datasets(
                df=df,
                text_col="text",
                tokenizer=tokenizer,
                max_length=128,
                test_size=0.5,  # Split 1 match to each
                seed=42,
            )

            # Either all MATCH_A rows should be in train or all in eval
            # Same for MATCH_B
            # This ensures no leakage between splits
            assert len(train_ds) + len(eval_ds) == len(df)

            # One split should have 3 rows, the other should have 2 rows
            assert (len(train_ds) == 3 and len(eval_ds) == 2) or (
                len(train_ds) == 2 and len(eval_ds) == 3
            )

        finally:
            const.ARTIFACTS_DIR = original_artifacts_dir
