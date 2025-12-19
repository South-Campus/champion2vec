# 🎯 Champion2Vec

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Dataset-orange.svg)](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m)

**Applied Deep Learning Project**

This project adapts player2vec-style masked language modeling to League of Legends champion event timelines. Using the public GPTilt "lol-ultimate-events-challenger-10m" dataset, we tokenize full per-champion match logs (kills, items, wards, monsters, etc.) into long sequences and train a Longformer-based MLM to reconstruct masked events. We then extract hidden-state embeddings to produce champion representations, cluster them, and visualize emergent play styles (roles, positions, archetypes).

Backlog: [Excel](https://docs.google.com/spreadsheets/d/1C5tFj23YjMj-3GHBDXovASa85mmKEZgGZQwpRJv7SsM/edit?gid=0#gid=0)

## Dataset

- **GPTilt — 10M Enriched Events from 10K LoL Challenger Matches**  
  [https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m)

## References

- **Longformer** (original paper): [https://arxiv.org/abs/2004.05150](https://arxiv.org/abs/2004.05150)
- **player2vec** (method inspiration): [https://arxiv.org/abs/2404.04234](https://arxiv.org/abs/2404.04234)

## Project Structure

```
champion2vec/
├── src/champion2vec/          # Main package
│   ├── __init__.py
│   ├── constants.py           # Package constants
│   ├── utils.py               # DB connections, utility functions
│   ├── map_utils.py           # GridMapper, RegionManager
│   └── events2text.py         # Event to text conversion helpers
├── pipelines/
│   ├── build_regions.py       # Script to build region model
│   └── preprocess_events.py   # Script to preprocess events to text
├── notebooks/
│   ├── exploratory_data_analysis.ipynb
│   ├── riot_api.ipynb
│   └── events2text.ipynb
├── artifacts/                  # Generated model artifacts
│   └── regions.pkl            # Saved region model
├── data/                       # Data files (DuckDB databases)
├── reports/                    # Reports and notes
├── pyproject.toml
├── README.md
└── .gitignore
```
## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- `uv` package manager ([installation guide](https://github.com/astral-sh/uv))

### Virtual Environment Setup

1. **Clone the repository**:
   ```sh
   git clone https://github.com/South-Campus/champion2vec.git
   cd champion2vec
   ```

2. **Install dependencies using uv**:
   ```sh
   uv sync
   ```

3. **Activate the virtual environment**:
   ```sh
   source .venv/bin/activate
   ```

### Deactivating the Virtual Environment

When you're done working, deactivate the virtual environment:
```sh
deactivate
```

## Project Workflow

### 1. Exploratory Data Analysis

Start with the `notebooks/exploratory_data_analysis.ipynb` notebook to understand the dataset structure.

This notebook uses utilities from `src/champion2vec`:
- **`champion2vec.utils`** - Database connections, utility functions
- **`champion2vec.map_utils`** - Mapping classes for spatial analysis

### 2. Build Region Model

To create the mapping algorithm and save its configuration, run the build script:

```bash
uv run pipelines/build_regions.py  
```

This script:
- Saves the region model to `artifacts/regions.pkl`
- The region logic can be customized by modifying `configs/regions_config.py`

### 3. Riot API Integration

The `notebooks/riot_api.ipynb` notebook demonstrates how to interact with the Riot Games API for fetching additional match data and player information.

### 4. Events to Text Conversion

The `notebooks/events2text.ipynb` notebook shows how to convert raw event data into text sequences for embedding models.

Helper functions for this conversion are stored in `src/champion2vec/events2text.py`.

### 5. Preprocess Events

To preprocess events from a DuckDB database into text format:

```bash
uv run pipelines/preprocess_events.py --db events.duckdb
```

Output will be saved to `data/processed_events.duckdb`.

## Configuration

### Region Configuration (`configs/regions_config.py`)

Customize map regions by modifying:
- `BASE_AND_LANES` - Base areas and lane definitions
- `MID_ADDITIONS` - Additional mid lane cells
- `TOP_RIVER_BOX` / `BOT_RIVER_BOX` - River area boundaries
- `RIVER_BAND_WIDTH` / `MID_BAND_WIDTH` - Band widths for region assignment

### Constants (`configs/constants.py`)

- `CHAMPIONS_URL` - League of Legends Data Dragon API for champion data
- `ITEM_URL` - League of Legends Data Dragon API for item data
- `ARTIFACTS_DIR` - Path to artifacts directory
- `REGIONS_PKL_PATH` - Path to saved region model

