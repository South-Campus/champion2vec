"""Script to build and save the RegionManager to artifacts/regions.pkl."""
import pickle

from champion2vec.regions_constants import ARTIFACTS_DIR, REGIONS_PKL_PATH
from champion2vec.regions_constants import (
    BASE_AND_LANES,
    MID_ADDITIONS,
    TOP_RIVER_BOX,
    BOT_RIVER_BOX,
    RIVER_BAND_WIDTH,
    MID_BAND_WIDTH,
    MAPPER_CONFIG
)
from champion2vec.map_utils import RegionManager, GridMapper


def build_region_manager(mapper) -> RegionManager:
    """Build a fully-populated RegionManager for this mapper."""
    rg = RegionManager()

    for name, (x_min, x_max, y_min, y_max) in BASE_AND_LANES.items():
        rg.add_rectangle(name, x_min, x_max, y_min, y_max)

    for region_name, cells in MID_ADDITIONS.items():
        for gx, gy in cells:
            rg.add_cell(region_name, gx, gy)

    n_cols, n_rows = mapper.n_cols, mapper.n_rows
    max_sum = (n_cols - 1) + (n_rows - 1)
    mid_sum = max_sum / 2.0

    for gx in range(n_cols):
        for gy in range(n_rows):
            if rg.cell_to_region_name(gx, gy) is not None:
                continue

            s = gx + gy
            d_mid = abs(gy - gx)
            d_river = abs(s - mid_sum)
            blue_side = s <= mid_sum

            in_top = (TOP_RIVER_BOX["x_min"] <= gx <= TOP_RIVER_BOX["x_max"] and
                      TOP_RIVER_BOX["y_min"] <= gy <= TOP_RIVER_BOX["y_max"])
            in_bot = (BOT_RIVER_BOX["x_min"] <= gx <= BOT_RIVER_BOX["x_max"] and
                      BOT_RIVER_BOX["y_min"] <= gy <= BOT_RIVER_BOX["y_max"])

            if d_mid <= MID_BAND_WIDTH:
                region_name = "Blue_Mid" if blue_side else "Red_Mid"
            elif (in_top or in_bot) and d_river <= RIVER_BAND_WIDTH:
                region_name = "River_Top" if in_top else "River_Bot"
            elif blue_side:
                region_name = "Blue_Jungle_Bot" if gy < gx else "Blue_Jungle_Top"
            else:
                region_name = "Red_Jungle_Bot" if gy < gx else "Red_Jungle_Top"

            rg.add_cell(region_name, gx, gy)

    return rg


def main() -> None:
    """Build and save the RegionManager."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mapper = GridMapper(**MAPPER_CONFIG)
    rg = build_region_manager(mapper)
    with open(REGIONS_PKL_PATH, "wb") as f:
        pickle.dump(rg, f)
    print(f"RegionManager saved to '{REGIONS_PKL_PATH}'")


if __name__ == "__main__":
    main()


#to run: uv run python  .\pipelines\build_regions.py, this could be written in read me..