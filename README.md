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
│   ├── regions_constants.py   # Region definitions
│   ├── events2text.py         # Event to text conversion helpers
│   ├── experiment_config.py   # Experiment configuration dataclasses
│   └── main.py                # Main entry point
├── pipelines/
│   ├── __init__.py
│   ├── build_regions.py       # Script to build region model
│   ├── download_events.py     # Script to download events
│   ├── preprocess_events.py   # Script to preprocess events to text
│   └── run_experiment.py      # Script to run training experiments
├── notebooks/
│   ├── exploratory_data_analysis.ipynb  # Dataset exploration
│   ├── riot_api.ipynb          # Riot API interactions
│   ├── events2text.ipynb       # Event to text conversion demo
│   ├── preproccessing_analysis.ipynb  # Preprocessing analysis
│   └── masked_language_modelling.ipynb  # MLM training notebook
├── experiments/
│   ├── configs/                # YAML configuration files
│   │   ├── bert_small.yaml
│   │   └── longformer_small.yaml
│   └── logs/                   # Training log files
├── artifacts/                  # Generated model artifacts
├── data/                       # Data files (DuckDB databases)
├── reports/                    # Reports and notes
│   └── notes/                  # Analysis notes and CSVs
├── pyproject.toml
├── dataset_explanation.md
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

### Analyses

#### Exploratory Data Analysis
Start with the `notebooks/exploratory_data_analysis.ipynb` notebook to understand the dataset structure.

This notebook inspects streams a split of the original dataset and explores fields. Necessary text preprocessing steps for sequence generation are decided after these analyses.

#### Events2Text
The `notebooks/events2text.ipynb` notebook demonstrates event to text conversion for model input.

#### Riot API
The `notebooks/riot_api.ipynb` notebook shows Riot Games API integration for additional data.

#### Preprocessing Analysis
The `notebooks/preproccessing_analysis.ipynb` notebook analyzes preprocessing steps and data transformations further.

#### Masked Language Modelling
The `notebooks/masked_language_modelling.ipynb` notebook covers MLM training and evaluation.

### Pipeline

#### Donwload Events

To download a specific split or whole data from Huggingface to local as a DuckDB table (named events):
```bash
uv run pipelines/download_events.py --all 
or
uv run pipelines/download_events.py --split test_region_americas
```

#### Preprocess Events
To preprocess downloaded events table from DuckDB database into text formatted table (named player_text):
```bash
uv run pipelines/preprocess_events.py --db test_region_americas_all_rows.duckdb
```
Output saved to `data/processed_test_region_americas_all_rows.duckdb`.

#### Run Experiment
To run training experiments:
```bash
uv run pipelines/run_experiment.py --config longformer_small.yaml
```
Experiment configs are in `experiments/configs/`. Training logs are in `experiments/logs/`.

For detailed instructions on using experiments, refer to the [Modeling Documentation](docs/modeling.md).

## Configuration

### Region Configuration (`src/champion2vec/map_utils.py`)

Customize map regions by modifying:
- `BASE_AND_LANES` - Base areas and lane definitions
- `MID_ADDITIONS` - Additional mid lane cells
- `TOP_RIVER_BOX` / `BOT_RIVER_BOX` - River area boundaries
- `RIVER_BAND_WIDTH` / `MID_BAND_WIDTH` - Band widths for region assignment
- `REGIONS_PKL_PATH` - Path to saved region model

### Language Model Arguments (`experiments/configs/`)

- `data` - Change dataset location, table name, seed or field
- `tokenizer` - Change tokenization method
- `pretrain` - Change or add pre-training arguments
- `model` - Change the model and related architectural setup
- `train` - Change or add training arguments



