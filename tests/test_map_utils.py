import numpy as np
import pytest

import champion2vec.map_utils as map_utils


@pytest.fixture
def isolated_regions_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(map_utils, "REGIONS_PKL_PATH", tmp_path / "regions.pkl")


@pytest.mark.parametrize(
    ("x", "y", "expected_region"),
    [
        (1200.0, 1450.0, "BLUE_BASE"),
        (12400.0, 13200.0, "RED_BASE"),
        (1200.0, 8000.0, "BLUE_TOP"),
        (3500.0, 14000.0, "RED_TOP"),
        (7000.0, 1200.0, "BLUE_BOT"),
        (14000.0, 4000.0, "RED_BOT"),
        (2500.0, 14000.0, "TOP"),
        (13000.0, 500.0, "BOT"),
        (4250.0, 4750.0, "BLUE_MID"),
        (10250.0, 10250.0, "RED_MID"),
        (3750.0, 11750.0, "RIVER_TOP"),
        (11750.0, 2250.0, "RIVER_BOT"),
        (3250.0, 6250.0, "BLUE_JUNGLE_TOP"),
        (6250.0, 2250.0, "BLUE_JUNGLE_BOT"),
        (7750.0, 10750.0, "RED_JUNGLE_TOP"),
        (10750.0, 8250.0, "RED_JUNGLE_BOT"),
    ],
)
def test_position_to_region_with_real_coordinates(
    isolated_regions_cache, x, y, expected_region
):
    assert map_utils.position_to_region(x, y) == expected_region


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (np.nan, 500.0),
        (500.0, np.nan),
        (np.nan, np.nan),
    ],
)
def test_position_to_region_returns_nan_for_invalid_coordinates(
    isolated_regions_cache, x, y
):
    assert map_utils.position_to_region(x, y) == "NaN"
