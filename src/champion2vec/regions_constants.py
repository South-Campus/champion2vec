from pathlib import Path

# Rectangles defined as (x_min, x_max, y_min, y_max)
BASE_AND_LANES = {
    "BLUE_BASE": (0, 9, 0, 9),
    "RED_BASE": (20, 29, 20, 29),
    "BLUE_TOP": (0, 3, 10, 25),
    "RED_TOP": (4, 19, 26, 29),
    "BLUE_BOT": (10, 25, 0, 3),
    "RED_BOT": (26, 29, 4, 19),
    "TOP": (0, 5, 24, 29),
    "BOT": (24, 29, 0, 5),
}

# Manuelly added cells for mid lanes
MID_ADDITIONS = {
    "BLUE_MID": [(8, 9), (9, 8), (9, 9)],
    "RED_MID": [(20, 20), (20, 21), (21, 20)],
}

TOP_RIVER_BOX = {
    "x_min": 0,   
    "x_max": 29,
    "y_min": 0,
    "y_max": 29,
}

BOT_RIVER_BOX = {
    "x_min": 0,  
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