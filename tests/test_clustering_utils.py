import torch

from champion2vec.clustering_utils import attention_average_pool, attention_max_pool


def test_attention_max_pool_handles_mixed_masks_and_all_padding_rows():
    # Shape: (batch=3, seq_len=3, hidden_dim=2)
    hidden = torch.tensor(
        [
            # Case 1: mixed valid+padding tokens
            [[1.0, 10.0], [5.0, 2.0], [99.0, 99.0]],
            # Case 2: all tokens valid
            [[-1.0, 4.0], [3.0, -2.0], [2.0, 7.0]],
            # Case 3: all tokens padding -> should become zeros
            [[8.0, 8.0], [9.0, 9.0], [10.0, 10.0]],
        ]
    )
    mask = torch.tensor(
        [
            [1, 1, 0],  # ignore third token
            [1, 1, 1],  # use all tokens
            [0, 0, 0],  # no valid tokens
        ]
    )

    pooled = attention_max_pool(hidden, mask)

    expected = torch.tensor(
        [
            [5.0, 10.0],  # max over first two tokens only
            [3.0, 7.0],  # max over all tokens
            [0.0, 0.0],  # all-padding row is zeroed
        ]
    )

    assert pooled.shape == (3, 2)
    assert torch.allclose(pooled, expected)


def test_attention_average_pool_ignores_padding_and_treats_mask_two_as_valid():
    # Shape: (batch=3, seq_len=3, hidden_dim=2)
    hidden = torch.tensor(
        [
            # Case 1: one padding token
            [[2.0, 10.0], [4.0, 6.0], [100.0, 100.0]],
            # Case 2: Longformer-style mask value 2 should be valid
            [[1.0, 1.0], [5.0, 9.0], [3.0, 3.0]],
            # Case 3: all padding tokens -> clamped divisor, output zeros
            [[7.0, 7.0], [8.0, 8.0], [9.0, 9.0]],
        ]
    )
    mask = torch.tensor(
        [
            [1, 1, 0],  # average first two tokens
            [2, 0, 2],  # tokens 1 and 3 are valid
            [0, 0, 0],  # no valid tokens
        ]
    )

    pooled = attention_average_pool(hidden, mask)

    expected = torch.tensor(
        [
            [3.0, 8.0],  # ((2,10) + (4,6)) / 2
            [2.0, 2.0],  # ((1,1) + (3,3)) / 2
            [0.0, 0.0],  # all-padding row
        ]
    )

    assert pooled.shape == (3, 2)
    assert torch.allclose(pooled, expected)
