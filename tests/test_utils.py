"""Tests for champion2vec.utils metadata loading."""

from unittest.mock import patch

import champion2vec.utils as utils_module


def test_utils_import_without_network_calls():
    with patch.object(utils_module.requests, "get") as mock_get:
        import importlib

        importlib.reload(utils_module)
        mock_get.assert_not_called()


def test_champion_id_to_tag_returns_empty_for_invalid_id():
    with patch.object(utils_module, "_champion_data", return_value={}):
        assert utils_module.champion_id_to_tag("not-an-id") == []
