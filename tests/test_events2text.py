import pandas as pd

from champion2vec.events2text import (
    bin_value,
    player_events_to_text,
    tokens_from_binning,
    build_vocab,
    GRAMMAR_V0,
    GRAMMAR_V1,
    GRAMMAR_V4,
)


def test_bin_value():
    """Test that bin_value correctly categorizes values into bins."""
    bins = [0, 50, 100, 200, float("inf")]

    # Test normal cases
    assert bin_value(25, bins, "GOLD") == "GOLD_0_49"
    assert bin_value(75, bins, "GOLD") == "GOLD_50_99"
    assert bin_value(150, bins, "GOLD") == "GOLD_100_199"
    assert bin_value(999, bins, "GOLD") == "GOLD_200_PLUS"

    # Test edge cases
    assert bin_value(0, bins, "GOLD") == "GOLD_0_49"
    assert bin_value(49, bins, "GOLD") == "GOLD_0_49"
    assert bin_value(50, bins, "GOLD") == "GOLD_50_99"

    # Test zero token
    assert bin_value(0, bins, "CS", zero_token="CS_0") == "CS_0"

    # Test None
    assert bin_value(None, bins, "GOLD") == "GOLD_UNKNOWN"


def test_tokens_from_binning():
    """Test that tokens_from_binning generates the correct set of tokens."""
    bins = [0, 10, 20, 30, float("inf")]

    def simple_bin_fn(val):
        return bin_value(val, bins, "TEST")

    tokens = tokens_from_binning(bins, simple_bin_fn)

    # Should generate tokens for each bin range
    assert "TEST_0_9" in tokens
    assert "TEST_10_19" in tokens
    assert "TEST_20_29" in tokens
    assert "TEST_30_PLUS" in tokens
    assert len(tokens) == 4

    # Test with zero token
    tokens_with_zero = tokens_from_binning(bins, simple_bin_fn, include_zero=True)
    # When we pass 0 to bin_value, it goes into TEST_0_9, so it shouldn't add extra
    assert len(tokens_with_zero) >= 4


def test_player_events_to_text_basic():
    """Test that player_events_to_text generates valid text sequences."""
    # Create a minimal game dataframe for participant 1
    game_data = {
        "matchId": ["MATCH_123"] * 5,
        "timestamp": [0, 10000, 60000, 120000, 180000],  # 0s, 10s, 1min, 2min, 3min
        "type": ["LEVEL_UP", "CHAMPION_KILL", "ITEM_PURCHASED", "LEVEL_UP", "RESPAWN"],
        "participantId": [1, 1, 1, 1, 1],
        "positionX": [100, 200, 300, 400, 500],
        "positionY": [100, 200, 300, 400, 500],
        "championId_1": [412, 412, 412, 412, 412],  # Thresh
        "minionsKilled_1": [0, 5, 10, 15, 20],
        "jungleMinionsKilled_1": [0, 0, 0, 0, 0],
        "currentGold_1": [500, 600, 700, 800, 900],
        "positionX_1": [100, 200, 300, 400, 500],
        "positionY_1": [100, 200, 300, 400, 500],
        "level": [2, 0, 0, 3, 0],  # Level value only present for LEVEL_UP events
        "victimId": [0, 6, 0, 0, 0],  # Enemy top laner
        "numberOfAssists": [0, 0, 0, 0, 0],
        "itemId": [0, 0, 1001, 0, 0],  # Boots
    }

    df = pd.DataFrame(game_data)
    header, text = player_events_to_text(
        df, participant_id=1, grammar_config=GRAMMAR_V0
    )

    # Check header format
    assert "GAMESTART" in header
    assert "PID_1" in header
    assert "championID_412" in header
    assert "MATCH_123" in header

    # Check that text contains expected elements
    assert "MIN_0" in text
    assert "MIN_1" in text
    assert "MIN_2" in text
    assert "MIN_3" in text
    assert "TO_2" in text  # Level up to 2
    assert "TO_3" in text  # Level up to 3
    assert "EVENT CHAMPION_KILL ENEMY_TOP" in text
    assert "EVENT ITEM_PURCHASED ITEM_1001" in text
    assert "STATE" in text
    assert "INVENTORY" in text


def test_player_events_to_text_with_state_diff():
    """Test player_events_to_text with GRAMMAR_V4 (state_diff + items)."""
    # Create game data spanning multiple minutes to trigger STATE_DIFF
    game_data = {
        "matchId": ["MATCH_789"] * 6,
        "timestamp": [
            0,
            30000,
            60000,
            90000,
            120000,
            180000,
        ],  # 0s, 30s, 1min, 1.5min, 2min, 3min
        "type": [
            "LEVEL_UP",
            "CHAMPION_KILL",
            "ITEM_PURCHASED",
            "LEVEL_UP",
            "ITEM_PURCHASED",
            "RESPAWN",
        ],
        "participantId": [1, 1, 1, 1, 1, 1],
        "positionX": [100, 200, 300, 400, 500, 600],
        "positionY": [100, 200, 300, 400, 500, 600],
        "championId_1": [1, 1, 1, 1, 1, 1],  # Annie
        "minionsKilled_1": [0, 3, 8, 12, 18, 20],  # Increasing CS
        "jungleMinionsKilled_1": [0, 0, 2, 2, 5, 5],  # Increasing jungle CS
        "currentGold_1": [500, 650, 850, 1100, 1400, 1600],  # Increasing gold
        "positionX_1": [100, 200, 300, 400, 500, 600],
        "positionY_1": [100, 200, 300, 400, 500, 600],
        "level": [2, 0, 0, 3, 0, 0],
        "victimId": [0, 8, 0, 0, 0, 0],  # Enemy mid laner
        "numberOfAssists": [0, 0, 0, 0, 0, 0],
        "itemId": [0, 0, 1001, 0, 1056, 0],  # Boots and Ruby Crystal
    }

    df = pd.DataFrame(game_data)
    header, text = player_events_to_text(
        df, participant_id=1, grammar_config=GRAMMAR_V4
    )

    # Check header
    assert "GAMESTART" in header
    assert "championID_1" in header

    # GRAMMAR_V4: has STATE_DIFF, no STATE, no INVENTORY, has items
    assert "STATE_DIFF" in text
    assert (
        "STATE " not in text
    )  # No absolute state (note the space to avoid matching STATE_DIFF)
    assert "INVENTORY" not in text

    # Check items are included
    assert "EVENT ITEM_PURCHASED ITEM_1001" in text
    assert "EVENT ITEM_PURCHASED ITEM_1056" in text

    # Verify specific STATE_DIFF values based on our test data
    # MIN_1 (row 2, 60000ms): Gold diff = 850 - 500 = 350, CS lane diff = 8 - 0 = 8, CS jungle diff = 2 - 0 = 2
    assert "STATE_DIFF GOLD_DIFF_300_399 CSL_DIFF_6_8 CSJ_DIFF_0_3" in text

    # MIN_2 (row 4, 120000ms): Gold diff = 1400 - 850 = 550, CS lane diff = 18 - 8 = 10, CS jungle diff = 5 - 2 = 3
    assert "STATE_DIFF GOLD_DIFF_500_699 CSL_DIFF_9_11 CSJ_DIFF_0_3" in text

    # MIN_3 (row 5, 180000ms): Gold diff = 1600 - 1400 = 200, CS lane diff = 20 - 18 = 2, CS jungle diff = 5 - 5 = 0
    assert "STATE_DIFF GOLD_DIFF_200_299 CSL_DIFF_0_2 CSJ_DIFF_0" in text

    # Verify time markers
    assert "MIN_1" in text
    assert "MIN_2" in text
    assert "MIN_3" in text


def test_build_vocab_includes_all_token_types():
    """Test that build_vocab generates a complete vocabulary."""
    vocab = build_vocab(GRAMMAR_V0, items=[1001, 1002, 3089], champions=[1, 412])

    # Check special tokens
    assert "[PAD]" in vocab
    assert "[MASK]" in vocab
    assert "[CLS]" in vocab
    assert "[SEP]" in vocab
    assert "[UNK]" in vocab

    # Check structural tokens
    assert "GAMESTART" in vocab
    assert "EVENT" in vocab
    assert "STATE" in vocab
    assert "INVENTORY" in vocab

    # Check time tokens
    assert "MIN_0" in vocab
    assert "MIN_30" in vocab
    assert "MIN_60" in vocab

    # Check level tokens
    assert "LEVEL_1" in vocab
    assert "TO_2" in vocab
    assert "TO_18" in vocab

    # Check participant tokens
    assert "ENEMY_TOP" in vocab
    assert "ENEMY_JUNGLE" in vocab
    assert "ENEMY_MID" in vocab
    assert "ENEMY_BOT" in vocab
    assert "ENEMY_SUPPORT" in vocab

    # Check event types
    assert "CHAMPION_KILL" in vocab
    assert "ITEM_PURCHASED" in vocab
    assert "WARD_PLACED" in vocab

    # Check items
    assert "ITEM_1001" in vocab
    assert "ITEM_1002" in vocab
    assert "ITEM_3089" in vocab

    # Check champions
    assert "championID_1" in vocab
    assert "championID_412" in vocab

    # Check gold/cs bins
    assert "GOLD_0_49" in vocab
    assert "CS_LANE_0" in vocab

    # Verify vocab is properly indexed (sorted tokens)
    assert all(isinstance(v, int) for v in vocab.values())
    assert len(vocab) == len(set(vocab.values()))  # No duplicate indices
    assert min(vocab.values()) == 0
    assert max(vocab.values()) == len(vocab) - 1


def test_build_vocab_respects_grammar_config():
    """Test that build_vocab includes/excludes tokens based on grammar config."""
    # Grammar with state and inventory
    vocab_v0 = build_vocab(GRAMMAR_V0, items=[1001], champions=[1])
    assert "STATE" in vocab_v0
    assert "INVENTORY" in vocab_v0
    assert "ITEM_1001" in vocab_v0

    # Grammar without inventory
    vocab_v1 = build_vocab(GRAMMAR_V1, items=[1001], champions=[1])
    assert "STATE" in vocab_v1
    assert "INVENTORY" not in vocab_v1
    assert "ITEM_1001" not in vocab_v1  # Items excluded when include_items=False
