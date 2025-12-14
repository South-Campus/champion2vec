import numpy as np
import pandas as pd
from collections import defaultdict
from collections.abc import Iterable
from typing import Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pickle
from functools import lru_cache

from champion2vec.regions_constants import REGIONS_PKL_PATH
from champion2vec.regions_constants import MAPPER_CONFIG

class GridMapper:
    def __init__(self, x_min, x_max, y_min, y_max,
                 n_cols=30, n_rows=30):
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
        
        # Compute grid coordinates (will be NaN where input is NaN)
        gx = np.where(np.isnan(x), x, np.floor((x - self.x_min) / self.dx))
        gy = np.where(np.isnan(y), y, np.floor((y - self.y_min) / self.dy))            
        
        return gx, gy
    
class RegionManager:
    def __init__(self):
        # {region_name: set of (gx, gy)}
        self.regions: dict[str, set[Tuple[int, int]]] = defaultdict(set)
        # reverse lookup: {(gx, gy): region_name}
        self.cell_to_region: dict[Tuple[int, int], str] = {}

    # ----- editing API -----

    def add_cells(self, region_name: str,
                  cells: Iterable[Tuple[int, int]]) -> None:
        
        cells = set(cells)

        # remove each cell from its old region (if any)
        for cell in cells:
            old_region = self.cell_to_region.get(cell)
            if old_region is not None and old_region != region_name:
                self.regions[old_region].discard(cell)

        # add them to the target region
        self.regions[region_name].update(cells)

        # rebuild reverse lookup
        self._rebuild_lookup()

    def add_cell(self, region_name: str, gx: int, gy: int) -> None:
        
        self.add_cells(region_name, [(gx, gy)])

    def remove_cells(self, region_name: str,
                     cells: Iterable[Tuple[int, int]]) -> None:
        cells = set(cells)
        self.regions[region_name].difference_update(cells)
        self._rebuild_lookup()

    def set_cells(self, region_name: str,
                  cells: Iterable[Tuple[int, int]]) -> None:
        
        cells = set(cells)

        # remove these cells from other regions
        for cell in cells:
            old_region = self.cell_to_region.get(cell)
            if old_region is not None and old_region != region_name:
                self.regions[old_region].discard(cell)

        # set region cells
        self.regions[region_name] = cells
        self._rebuild_lookup()

    def add_rectangle(
        self,
        region_name: str,
        x_min: int,
        x_max: int,
        y_min: int,
        y_max: int,
    ) -> None:
        
        if x_max < x_min or y_max < y_min:
            raise ValueError("x_max must be >= x_min and y_max must be >= y_min")

        cells = [
            (gx, gy)
            for gx in range(x_min, x_max + 1)
            for gy in range(y_min, y_max + 1)
        ]
        self.add_cells(region_name, cells)

    # ----- lookup -----

    def _rebuild_lookup(self) -> None:
        lookup: dict[Tuple[int, int], str] = {}
        for name, cells in self.regions.items():
            for cell in cells:
                lookup[cell] = name
        self.cell_to_region = lookup

    def cell_to_region_name(self, gx: int, gy: int) -> str | None:
        return self.cell_to_region.get((gx, gy))

    # ----- plotting -----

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
        figsize=(18,18),
    ):
        
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        # 0) optional background image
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

        # 1) Optional light grid
        if draw_full_grid:
            # vertical lines
            for gx in range(grid_mapper.n_cols + 1):
                x = grid_mapper.x_min + gx * grid_mapper.dx
                ax.axvline(x, linewidth=grid_linewidth, alpha=grid_alpha, color="gray")

            # horizontal lines
            for gy in range(grid_mapper.n_rows + 1):
                y = grid_mapper.y_min + gy * grid_mapper.dy
                ax.axhline(y, linewidth=grid_linewidth, alpha=grid_alpha, color="gray")

        # 2) Colored rectangles for region cells
        region_names = list(self.regions.keys())
        n_regions = len(region_names)
        if n_regions > 0:
            cmap = plt.get_cmap("tab20", n_regions)
            region_to_color = {
                name: cmap(i) for i, name in enumerate(region_names)
            }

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

        # 3) Add cell labels (gx, gy) as text for every cell in the grid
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

        # 4) Legend: map region colors -> region names
        if show_legend and n_regions > 0:
            legend_handles = []
            for region_name in region_names:
                color = region_to_color[region_name]
                handle = patches.Patch(
                    facecolor=color,
                    edgecolor="black",
                    linewidth=1,
                    label=region_name,
                )
                legend_handles.append(handle)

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


@lru_cache(maxsize=1)
def get_region_manager():
    """Load the RegionManager from artifacts/regions.pkl."""
    if not REGIONS_PKL_PATH.exists():
        raise FileNotFoundError(
            f"Region model not found at {REGIONS_PKL_PATH}. "
            "Run 'python -m champion2vec.scripts.build_regions' first."
        )
    with open(REGIONS_PKL_PATH, "rb") as f:
        return pickle.load(f)


def position_to_region(position_x: float, position_y: float) -> str | None:
    """Convert x,y coordinates to region name."""
    if pd.isna(position_x) or pd.isna(position_y):
        return np.nan

    x_arr = np.array([position_x], dtype=float)
    y_arr = np.array([position_y], dtype=float)

    if np.isnan(x_arr[0]) or np.isnan(y_arr[0]):
        return None

    mapper = GridMapper(**MAPPER_CONFIG)
    gx_arr, gy_arr = mapper.xy_to_cell(x_arr, y_arr)
    gx, gy = int(gx_arr[0]), int(gy_arr[0])

    rg = get_region_manager()
    return rg.cell_to_region_name(gx, gy)
