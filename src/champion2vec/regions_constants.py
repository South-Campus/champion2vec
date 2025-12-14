from pathlib import Path

# Paths (relative to project root)
ARTIFACTS_DIR = Path("artifacts")
REGIONS_PKL_PATH = ARTIFACTS_DIR / "regions.pkl"

# Rectangles defined as (x_min, x_max, y_min, y_max)
BASE_AND_LANES = {
    "Blue_Base": (0, 9, 0, 9),
    "Red_Base": (20, 29, 20, 29),
    "Blue_Top": (0, 3, 10, 25),
    "Red_Top": (4, 19, 26, 29),
    "Blue_Bot": (10, 25, 0, 3),
    "Red_Bot": (26, 29, 4, 19),
    "Top": (0, 5, 24, 29),
    "Bot": (24, 29, 0, 5),
}

# Manuelly added cells for mid lanes
MID_ADDITIONS = {
    "Blue_Mid": [(8, 9), (9, 8), (9, 9)],
    "Red_Mid": [(20, 20), (20, 21), (21, 20)],
}

# River boxes (fill these with your actual values)
TOP_RIVER_BOX = {
    "x_min": 0,   # TODO: put your real numbers
    "x_max": 29,
    "y_min": 0,
    "y_max": 29,
}

BOT_RIVER_BOX = {
    "x_min": 0,   # TODO: put your real numbers
    "x_max": 29,
    "y_min": 0,
    "y_max": 29,
}

# Band widths
RIVER_BAND_WIDTH = 2
MID_BAND_WIDTH = 2

MAPPER_CONFIG = dict(
        x_min=0,
        x_max=15000,
        y_min=0,
        y_max=15000,
        n_cols=30,
        n_rows=30,
    )