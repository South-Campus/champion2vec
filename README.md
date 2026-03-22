# 🎯 Champion2Vec

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Dataset-orange.svg)](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m)

**Applied Deep Learning Project**

This project adapts player2vec-style masked language modeling to League of Legends in-game events. Using the public GPTilt "lol-ultimate-events-challenger-10m" dataset, we tokenize full per-champion match logs (kills, items, wards, monsters, etc.) into long sequences and train BERT/Longformer MLMs to reconstruct masked events. We then extract hidden-state embeddings to produce champion representations, cluster them, and visualize emergent play styles (roles, champion classes).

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
|   ├── clustering_utils.py    # Inference functions 
│   ├── constants.py           # Package constants
│   ├── regions_constants.py   # Region definitions
│   ├── events2text.py         # Event to text conversion helpers
│   ├── experiment_config.py   # Experiment configuration dataclasses
|   ├── inference_config.py    # Inference configuration dataclasses
│   ├── main.py                # Main entry point
│   ├── utils.py               # DB connections, utility functions
│   └── map_utils.py           # GridMapper, RegionManager
├── pipelines/
│   ├── download_events.py     # Script to download events from HF
│   ├── preprocess_events.py   # Script to preprocess events to text
│   └── run_experiment.py      # Script to run training experiments
├── notebooks/
│   ├── exploratory_data_analysis.ipynb  # Dataset exploration
│   ├── events2text.ipynb                # Event to text conversion demo
│   ├── preproccessing_analysis.ipynb    # Preprocessing analysis
│   └── masked_language_modelling.ipynb  # MLM training notebook
├── experiments/
│   ├── configs/                # YAML experiment configuration files
│   │   ├── bert_small.yaml
│   │   └── longformer_small.yaml
│   └── logs/                   # Training log files
├── docs/
│   └── modeling.md             # Modeling guide and experiment 
|   └── dataset_explanation.md  # Explanation of fields and events
├── artifacts/                  # Region artifacts 
├── data/                       # Data files (DuckDB databases)
├── notes/                      # Notes for project tracking (developer use)
├── streamlit/                  
│   └── cluster_analysis_app.py             # Interactive streamlit app for clustering analysis
├── pyproject.toml
├── README.md
└── .gitignore
```
## Setup Instructions

### Prerequisites

- Python 3.14 or higher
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
   - PyTorch with CUDA is intentionally **not** managed through the default `uv sync` dependency set, because the correct wheel depends on the CUDA version available on your machine.

   - After installing the project dependencies, install the matching PyTorch build (check `nvidia-smi`) manually with `uv`:
   ```sh
   uv pip install torch --index-url https://download.pytorch.org/whl/cu130
   ```

3. **Activate the virtual environment**:
   ```sh
   source .venv/bin/activate
   ```

   **if champion2vec module is not found, run:**
   ```sh
   uv sync --reinstall-package champion2vec
   ```

4. **Install and enable pre-commit hooks (for developers)**:
   ```sh
   uvx pre-commit install --install-hooks
   ```

   Run hooks manually at any time:
   ```sh
   uvx pre-commit run --all-files
   ```

### Deactivating the Virtual Environment

When you're done working, deactivate the virtual environment:
```sh
deactivate
```

# Project Workflow

The repository supports two ways of working. For a deeper understanding of the data and modeling decisions, the notebooks directory walks through each stage — from dataset exploration to preprocessing and MLM training. For running the full workflow end-to-end without the exploratory steps, the pipelines directory covers everything: downloading, preprocessing, training, hidden state extraction, and clustering. In order to run the whole workflow, you can refer [the Pipeline Section](#pipeline).

## Analyses

#### Exploratory Data Analysis
Start with the [`notebooks/exploratory_data_analysis.ipynb`](notebooks/exploratory_data_analysis.ipynb) notebook to explore the dataset structure.

This notebook inspects streams a split of the original dataset and explores fields. Necessary text preprocessing steps for sequence generation are decided after these analyses.

#### Events2Text
The [`notebooks/events2text.ipynb`](notebooks/events2text.ipynb) notebook demonstrates event to text conversion for model input. Refer to this notebook to see how sequences will look like.

#### Masked Language Modelling
The [`notebooks/masked_language_modelling.ipynb`](notebooks/masked_language_modelling.ipynb) notebook covers MLM training and evaluation. (for developers)

#### Clustering Analysis
The [`notebooks/cluster_analysis.ipynb`](notebooks/cluster_analysis.ipynb) notebook is for clustering analysis using trained models. Hidden states from language models are extracted and pooled for creating one vector embedding per champion. Then, several clustering methods are implemented for visualization. An interactive streamlit app is built for better user experience.

## Pipeline

#### Donwload Events

To download a specific split or whole data from Huggingface to local as a DuckDB table (named events), if download process gets interrupted, script continues from where it's left (in case otherwise is stated via --fresh flag):
```bash
uv run pipelines/download_events.py --all 
or
uv run pipelines/download_events.py --split test_region_americas
```

#### Preprocess Events
To preprocess downloaded events table in a DuckDB database into text formatted table (named player_text):
```bash
uv run pipelines/preprocess_events.py --db test_region_americas_all_rows.duckdb
```
Output saved to `test_region_americas_all_rows.duckdb` under the new table: `player_text`. This script also creates the vocabulary jsın file under [artifacts/](artifacts/).

#### Run Experiment
To run training experiments:
```bash
uv run pipelines/run_experiment.py --config bert_L6_H385_A6.yaml
```
**Experiment Structure:**
- **Configs:** `experiments/configs/`
- **Training logs:** `experiments/training_logs/`
- **Naming convention:** `{model_type}_{num_layers}_{hidden_dim}_{num_heads}`
  - Example: `bert_L6_H384_A6` → BERT with 6 layers, 385 hidden dimensions, 6 attention heads 

For detailed instructions on using experiments, refer to the [Modeling Documentation](docs/modeling.md).

### Run Inference (Create Embeddings)
To run a specific pre-trained model on a specified dataset and create embeddings using hidden states:
```bash
uv run pipelines/run_inference.py --config bert_small_max_10k.yaml
```
Inference configs are in `experiments/inference_configs/`. Embeddings are saved under `artifacts/embeddings/`. These embeddings are used for visualization in an interactive streamlit app.

#### Cluster Explorer (Streamlit)
To launch the interactive streamlit app:
```bash
uv run streamlit run streamlit/cluster_analysis_app.py
```

## Configuration

### Language Model Arguments (`experiments/configs/`)

- `data` - Change dataset location, table name, seed or field
- `tokenizer` - Change tokenization method
- `pretrain` - Change or add pre-training arguments
- `model` - Change the model and related architectural setup
- `train` - Change or add training arguments

### Inference Arguments (`src/champion2vec/inference_config.py`)

- `db_path`- Selection of sample dataset
- `model_path` - Selection of model for inference
- `pca_components` - PCA dim for reduction
- `tsne_components` - t-SNE dim for visualization
- `gmm_components` - # of clusters 
