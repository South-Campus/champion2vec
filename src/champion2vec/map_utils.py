"""
Map utilities for converting coordinates to grid cells and regions.

Contains:
- GridMapper: Converts x,y coordinates to grid cells
- RegionManager: Maps grid cells to named regions
- get_or_build_region_manager(): Loads or builds the region model
- position_to_region(): Converts coordinates to region names, used in event processing
"""

import pickle
from collections import defaultdict
from collections.abc import Iterable
from typing import Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from champion2vec.constants import REGIONS_PKL_PATH

# -------------------------------------------------
# Region Configuration Constants
# -------------------------------------------------

MAPPER_CONFIG = {
    "x_min": 0,
    "x_max": 15000,
    "y_min": 0,
    "y_max": 15000,
    "n_cols": 30,
    "n_rows": 30,
}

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

# Manually added cells for mid lanes
MID_ADDITIONS = {
    "BLUE_MID": [(8, 9), (9, 8), (9, 9)],
    "RED_MID": [(20, 20), (20, 21), (21, 20)],
}

# All region tokens (for vocab building) events2text.py will use this to build vocab, not used in this file.
ALL_REGION_TOKENS = (
    set(BASE_AND_LANES)
    | set(MID_ADDITIONS)
    | {
        "RIVER_TOP",
        "RIVER_BOT",
        "BLUE_JUNGLE_BOT",
        "BLUE_JUNGLE_TOP",
        "RED_JUNGLE_BOT",
        "RED_JUNGLE_TOP",
    }
)

TOP_RIVER_BOX = {"x_min": 0, "x_max": 29, "y_min": 15, "y_max": 29}
BOT_RIVER_BOX = {"x_min": 0, "x_max": 29, "y_min": 0, "y_max": 14}

RIVER_BAND_WIDTH = 2
MID_BAND_WIDTH = 2


# -------------------------------------------------
# GridMapper
# -------------------------------------------------


class GridMapper:
    """Converts x,y coordinates to grid cell indices."""

    def __init__(self, x_min, x_max, y_min, y_max, n_cols=30, n_rows=30):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.n_cols = n_cols
        self.n_rows = n_rows
        self.dx = (x_max - x_min) / n_cols
        self.dy = (y_max - y_min) / n_rows

    def xy_to_cell(self, x, y):
        """Convert x, y coordinates to grid cell indices (gx, gy)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        gx = np.where(np.isnan(x), x, np.floor((x - self.x_min) / self.dx))
        gy = np.where(np.isnan(y), y, np.floor((y - self.y_min) / self.dy))
        return gx, gy


# -------------------------------------------------
# RegionManager
# -------------------------------------------------


class RegionManager:
    """Maps grid cells to named regions."""

    def __init__(self):
        self.regions = defaultdict(set)
        self._cell_to_region = None  # Built by finalize()

    def add_cells(self, region_name: str, cells: Iterable[Tuple[int, int]]):
        cells = set(cells)
        self.regions[region_name].update(cells)

    def add_cell(self, region_name: str, gx: int, gy: int):
        self.regions[region_name].add((gx, gy))

    def add_rectangle(
        self, region_name: str, x_min: int, x_max: int, y_min: int, y_max: int
    ):
        if x_max < x_min or y_max < y_min:
            raise ValueError("x_max must be >= x_min and y_max must be >= y_min")
        cells = [
            (gx, gy) for gx in range(x_min, x_max + 1) for gy in range(y_min, y_max + 1)
        ]
        self.add_cells(region_name, cells)

    def finalize(self):
        # Build cells to region mapping
        self._cell_to_region = {
            cell: name for name, cells in self.regions.items() for cell in cells
        }

    def cell_to_region_name(self, gx: int, gy: int):
        if self._cell_to_region is None:
            raise RuntimeError("Call finalize() before performing lookups")
        return self._cell_to_region.get((gx, gy))

    def plot(
        self,
        grid_mapper,
        image=None,
        *,
        ax=None,
        draw_full_grid=True,
        grid_linewidth=0.1,
        grid_alpha=0.7,
        region_linewidth=1,
        show_cell_labels=True,
        show_legend=True,
        region_face_alpha=0.25,
        figsize=(18, 18),
    ):
        """Plot the region map."""
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        if image is not None:
            ax.imshow(
                image,
                extent=[
                    grid_mapper.x_min,
                    grid_mapper.x_max,
                    grid_mapper.y_min,
                    grid_mapper.y_max,
                ],
                origin="upper",
            )

        if draw_full_grid:
            for gx in range(grid_mapper.n_cols + 1):
                x = grid_mapper.x_min + gx * grid_mapper.dx
                ax.axvline(x, linewidth=grid_linewidth, alpha=grid_alpha, color="gray")
            for gy in range(grid_mapper.n_rows + 1):
                y = grid_mapper.y_min + gy * grid_mapper.dy
                ax.axhline(y, linewidth=grid_linewidth, alpha=grid_alpha, color="gray")

        region_names = list(self.regions.keys())
        n_regions = len(region_names)
        if n_regions > 0:
            cmap = plt.get_cmap("tab20", n_regions)
            region_to_color = {name: cmap(i) for i, name in enumerate(region_names)}

            for region_name, cells in self.regions.items():
                edgecolor = region_to_color[region_name]
                r, g, b, _ = edgecolor
                facecolor = (r, g, b, region_face_alpha)

                for gx, gy in cells:
                    x0 = grid_mapper.x_min + gx * grid_mapper.dx
                    y0 = grid_mapper.y_min + gy * grid_mapper.dy
                    rect = patches.Rectangle(
                        (x0, y0),
                        grid_mapper.dx,
                        grid_mapper.dy,
                        fill=True,
                        linewidth=region_linewidth,
                        edgecolor=edgecolor,
                        facecolor=facecolor,
                    )
                    ax.add_patch(rect)

        if show_cell_labels:
            for gx in range(grid_mapper.n_cols):
                for gy in range(grid_mapper.n_rows):
                    x_center = grid_mapper.x_min + (gx + 0.5) * grid_mapper.dx
                    y_center = grid_mapper.y_min + (gy + 0.5) * grid_mapper.dy
                    ax.text(
                        x_center,
                        y_center,
                        f"({gx},{gy})",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="black",
                        bbox=dict(
                            boxstyle="round,pad=0.3",
                            facecolor="white",
                            alpha=0.3,
                            edgecolor="none",
                        ),
                    )

        if show_legend and n_regions > 0:
            legend_handles = [
                patches.Patch(
                    facecolor=region_to_color[name],
                    edgecolor="black",
                    linewidth=1,
                    label=name,
                )
                for name in region_names
            ]
            ax.legend(
                handles=legend_handles,
                title="Regions",
                loc="upper right",
                framealpha=0.7,
            )

        ax.set_xlim(grid_mapper.x_min, grid_mapper.x_max)
        ax.set_ylim(grid_mapper.y_min, grid_mapper.y_max)
        ax.set_aspect("equal", adjustable="box")
        return fig, ax


# -------------------------------------------------
# Region Building
# -------------------------------------------------


def _build_region_manager(mapper: GridMapper) -> RegionManager:
    """Build a fully-populated RegionManager."""
    rg = RegionManager()

    # Add base and lane rectangles
    for name, (x_min, x_max, y_min, y_max) in BASE_AND_LANES.items():
        rg.add_rectangle(name, x_min, x_max, y_min, y_max)

    # Add manual mid lane cells
    for region_name, cells in MID_ADDITIONS.items():
        for gx, gy in cells:
            rg.add_cell(region_name, gx, gy)

    # Collect all assigned cells (before finalize)
    assigned_cells = set()
    for cells in rg.regions.values():
        assigned_cells.update(cells)

    # Fill remaining cells with jungle/river regions
    n_cols, n_rows = mapper.n_cols, mapper.n_rows
    max_sum = (n_cols - 1) + (n_rows - 1)
    mid_sum = max_sum / 2.0

    for gx in range(n_cols):
        for gy in range(n_rows):
            if (gx, gy) in assigned_cells:
                continue

            s = gx + gy
            d_mid = abs(gy - gx)
            d_river = abs(s - mid_sum)
            blue_side = s <= mid_sum

            in_top = (
                TOP_RIVER_BOX["x_min"] <= gx <= TOP_RIVER_BOX["x_max"]
                and TOP_RIVER_BOX["y_min"] <= gy <= TOP_RIVER_BOX["y_max"]
            )
            in_bot = (
                BOT_RIVER_BOX["x_min"] <= gx <= BOT_RIVER_BOX["x_max"]
                and BOT_RIVER_BOX["y_min"] <= gy <= BOT_RIVER_BOX["y_max"]
            )

            if d_mid <= MID_BAND_WIDTH:
                region_name = "BLUE_MID" if blue_side else "RED_MID"
            elif (in_top or in_bot) and d_river <= RIVER_BAND_WIDTH:
                region_name = "RIVER_TOP" if in_top else "RIVER_BOT"
            elif blue_side:
                region_name = "BLUE_JUNGLE_BOT" if gy < gx else "BLUE_JUNGLE_TOP"
            else:
                region_name = "RED_JUNGLE_BOT" if gy < gx else "RED_JUNGLE_TOP"

            rg.add_cell(region_name, gx, gy)

    rg.finalize()
    return rg


# -------------------------------------------------
# to Call
# -------------------------------------------------


def get_or_build_region_manager() -> RegionManager:
    """Load RegionManager from artifacts/regions.pkl, or build and save if missing."""
    if REGIONS_PKL_PATH.exists():
        with open(REGIONS_PKL_PATH, "rb") as f:
            rg = pickle.load(f)
        # Guard against stale pickle missing finalize() artifacts
        if rg._cell_to_region is not None:
            return rg
        print("Stale region model detected, rebuilding...")

    # Build and save
    print(f"Building region model (saving to {REGIONS_PKL_PATH})...")
    mapper = GridMapper(**MAPPER_CONFIG)
    rg = _build_region_manager(mapper)

    REGIONS_PKL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGIONS_PKL_PATH, "wb") as f:
        pickle.dump(rg, f)

    return rg


def position_to_region(position_x: float, position_y: float):
    """Convert x,y coordinates to region name."""
    if pd.isna(position_x) or pd.isna(position_y):
        return "NaN"

    x_arr = np.array([position_x], dtype=float)
    y_arr = np.array([position_y], dtype=float)

    if np.isnan(x_arr[0]) or np.isnan(y_arr[0]):
        return "NaN"

    mapper = GridMapper(**MAPPER_CONFIG)
    gx_arr, gy_arr = mapper.xy_to_cell(x_arr, y_arr)
    gx, gy = int(gx_arr[0]), int(gy_arr[0])

    rg = get_or_build_region_manager()
    return rg.cell_to_region_name(gx, gy)
