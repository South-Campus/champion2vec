import numpy as np
import pickle
from pathlib import Path
from functools import lru_cache
import pandas as pd

from utils.map_utils import RegionManager
from scripts.regions_config import (
    BASE_AND_LANES,
    MID_ADDITIONS,
    TOP_RIVER_BOX,
    BOT_RIVER_BOX,
    RIVER_BAND_WIDTH,
    MID_BAND_WIDTH,
    mapper,  # GridMapper instance
)


def build_region_manager(mapper) -> RegionManager:
    """Build a fully-populated RegionManager for this mapper."""
    rg = RegionManager()

    # 1) Base/top/bot rectangles from config
    for name, (x_min, x_max, y_min, y_max) in BASE_AND_LANES.items():
        rg.add_rectangle(name, x_min, x_max, y_min, y_max)

    # 2) Mid lane seed cells
    for region_name, cells in MID_ADDITIONS.items():
        for gx, gy in cells:
            rg.add_cell(region_name, gx, gy)

    # 3) Auto-assign remaining cells: mid, river, jungles
    n_cols = mapper.n_cols
    n_rows = mapper.n_rows

    river_band_width = RIVER_BAND_WIDTH
    mid_band_width = MID_BAND_WIDTH

    max_sum = (n_cols - 1) + (n_rows - 1)
    mid_sum = max_sum / 2.0
    river_sum_1 = mid_sum

    top_x_min = TOP_RIVER_BOX["x_min"]
    top_x_max = TOP_RIVER_BOX["x_max"]
    top_y_min = TOP_RIVER_BOX["y_min"]
    top_y_max = TOP_RIVER_BOX["y_max"]

    bot_x_min = BOT_RIVER_BOX["x_min"]
    bot_x_max = BOT_RIVER_BOX["x_max"]
    bot_y_min = BOT_RIVER_BOX["y_min"]
    bot_y_max = BOT_RIVER_BOX["y_max"]

    for gx in range(n_cols):
        for gy in range(n_rows):

            # skip any cell that already belongs to a pre-defined region
            if rg.cell_to_region_name(gx, gy) is not None:
                continue

            s = gx + gy
            d_mid = abs(gy - gx)
            d_river_1 = abs(s - river_sum_1)

            blue_side = (s <= mid_sum)

            in_top_box = (
                top_x_min <= gx <= top_x_max
                and top_y_min <= gy <= top_y_max
            )
            in_bot_box = (
                bot_x_min <= gx <= bot_x_max
                and bot_y_min <= gy <= bot_y_max
            )

            # Decide region name
            if d_mid <= mid_band_width:
                region_name = "Blue_Mid" if blue_side else "Red_Mid"

            elif (
                (in_top_box and d_river_1 <= river_band_width)
                or (in_bot_box and d_river_1 <= river_band_width)
            ):
                region_name = "River_Top" if in_top_box else "River_Bot"

            else:
                if blue_side:
                    region_name = (
                        "Blue_Jungle_Bot" if gy < gx else "Blue_Jungle_Top"
                    )
                else:
                    region_name = (
                        "Red_Jungle_Bot" if gy < gx else "Red_Jungle_Top"
                    )

            rg.add_cell(region_name, gx, gy)

    return rg

def save_region_manager() -> RegionManager:
    
    rg = build_region_manager(mapper)
    with open('scripts/regions.pkl', "wb") as f:
        pickle.dump(rg, f)
    return rg


@lru_cache(maxsize=1)
def get_region_manager() -> RegionManager:
        
    with open('scripts/regions.pkl', "rb") as f:
        return pickle.load(f)
    # If file not there yet, build & save
    return save_region_manager(REGIONS_PKL_PATH)


def position_to_region(position_x: float, position_y: float) -> str | None:
    
    # Handle missing values
    if pd.isna(position_x) or pd.isna(position_y):
        return np.nan 

    x_arr = np.array([position_x], dtype=float)
    y_arr = np.array([position_y], dtype=float)

    if np.isnan(x_arr[0]) or np.isnan(y_arr[0]):
        return None

    gx_arr, gy_arr = mapper.xy_to_cell(x_arr, y_arr)
    gx = int(gx_arr[0])
    gy = int(gy_arr[0])

    rg = get_region_manager()
    return rg.cell_to_region_name(gx, gy)


def main() -> None:
    
    save_region_manager()
    print(f"RegionManager saved to 'scripts/regions.pkl'")


if __name__ == "__main__":
    main()
