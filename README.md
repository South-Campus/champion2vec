# 🎯 Champion2Vec

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Dataset-orange.svg)](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m)

**Applied Deep Learning Project**

This project adapts player2vec-style ([paper](https://arxiv.org/pdf/2404.04234)) masked language modeling to League of Legends in-game events. Using the public GPTilt "lol-ultimate-events-challenger-10m" dataset, we extract player logs (kills, items, wards, monsters, etc.) and convert into long sequences of match events (player starts the match and the match ends in one sequence of events) and train BERT MLMs to reconstruct masked events. After pre-training BERT with this objective, we extract hidden-state embeddings to produce champion representations, cluster them, and visualize emergent play styles (positions and classes).

Positions: Top Lane, Support, ADC etc. (specific locations and roles in League of Legends.)  
Classes: Marksman, Mage, Tank etc. (specific champion tags determined by League of Legends API)

Please refer to section [Project Summary](#project-summary)
 for a detailed summary of this project, our aim, experimentations and findings.

## Dataset

- **GPTilt — 10M Enriched Events from 10K LoL Challenger Matches**  
  [https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m)

## References

- **player2vec** (method inspiration): [https://arxiv.org/abs/2404.04234](https://arxiv.org/abs/2404.04234)

## Project Structure

```sh
champion2vec/
├── src/champion2vec/              # Main package
│   ├── clustering_utils.py        # Pooling (max/avg), PCA, t-SNE, UMAP, GMM
│   ├── constants.py               # Path constants (DATA_DIR, ARTIFACTS_DIR, etc.)
│   ├── events2text.py             # Event→text conversion, grammar configs, vocab builder
│   ├── experiment_config.py       # Experiment configuration dataclasses
│   ├── inference_config.py        # Inference configuration dataclasses
│   ├── map_utils.py               # Position encoding
│   ├── main.py                    # Main entry point
│   └── utils.py                   # Champion/item ID lookups, DB utilities
├── pipelines/
│   ├── download_events.py         # Download events from HuggingFace to DuckDB
│   ├── preprocess_events.py       # Convert events to text sequences (player_text table)
│   ├── run_experiment.py          # Train BERT MLM models
│   ├── run_inference.py           # Extract champion embeddings from trained models
|   └── split_dataset_champions.py  # Split dataset for holdout evaluation
├── notebooks/
│   ├── exploratory_data_analysis.ipynb  # Dataset exploration
│   ├── events2text.ipynb                # Event→text conversion demo
│   ├── masked_language_modeling.ipynb   # MLM training notebook
│   └── cluster_analysis.ipynb           # Clustering analysis notebook
├── experiments/
│   ├── configs/                   # YAML model configs (bert_L{layers}_H{hidden}_A{heads}.yaml)
│   ├── inference_configs/         # YAML inference configs
│   └── training_logs/             # Timestamped training log files
├── artifacts/
│   ├── vocab_*.json               # Vocabulary files (per grammar version)
│   ├── regions.pkl                # Map region definitions
│   ├── runs/                      # Model checkpoints (gitignored)
│   └── embeddings/                # Precomputed champion embeddings
├── streamlit/
│   └── cluster_analysis_app.py    # Interactive cluster explorer
├── tests/                         # Pytests
├── docs/
│   ├── dataset_explained.md       # Dataset field explanations
│   └── language_modeling_explained.md  # Language modeling guide
├── references/                    # Reference files and images
├── data/                          # DuckDB databases (gitignored)
├── .github/workflows/             # CI/CD workflows
├── pyproject.toml
└── README.md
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
   - PyTorch with CUDA (crucial for ML training) is intentionally **not** managed through the default `uv sync` dependency set, because the correct wheel depends on the CUDA version available on your machine.

   - After installing the project dependencies, install the matching PyTorch build (check `nvidia-smi`) manually with `uv`:
   ```sh
   uv pip install torch --index-url https://download.pytorch.org/whl/cu130
   ```

3. **Activate the virtual environment**:
   ```sh
   source .venv/bin/activate
   ```

   **if champion2vec module is not found error occurs, run:**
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

# Project Summary

The repository supports two ways of working. For a deeper understanding of the data and modeling decisions, the notebooks directory walks through each stage — from dataset exploration to preprocessing, and from MLM training to clustering analysis. For running the full workflow end-to-end without the exploratory steps, the pipelines directory covers everything: downloading, preprocessing, training, and inference. Streamlit app works with static stored extracted embeddings, one can interact with the app without running the ML pipeline, [Cluster Explorer Streamlit](#streamlit).

## 1. Project Goal

  Champion2Vec applies masked language modeling (MLM)
  to League of Legends in-game events to learn champion
  embeddings. The core idea (inspired by player2vec)
  is:

   1. Convert game events (kills, items, wards, 
  monsters) into text sequences, there should be one sequence of events for each player's each match.
   2. Train a BERT model to predict masked tokens in 
  these sequences.
   3. Extract hidden-state embeddings for each player-match sequence from BERT using max/average pooling. Then take an overall average per champion for representative embeddings.
   4. Reduce the dimension of each embedding and cluster them, compare results with ground-truth positions (Top Lane, Mid Lane etc.) and classes (tags such as Mage/Marksman).

   Our main aim is to understand if these embeddings are repsentative of roles and tags, meaning that BERT essentially got the grasp of a champion's role in the game looking at the events sequence they created.

   Note: Longformer was initially considered for longer
   sequences and it is used in the original paper as well, but BERT was chosen since the final
   sequence length (768 tokens) is well within BERT's
   capabilities.


## Methodology (Workflow)

NOTE: The published version of this repository already contains training logs and extracted embeddings from trained models. One can run the visualization (analysis) app without running ML pipeline from scratch, skip to [Cluster Explorer Streamlit](#streamlit)

#### Download Events

First, we downloaded data from [HuggingFace League of Legends Event Dataset](https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m) into a DuckDB database file.

```bash
uv run pipelines/download_events.py --all 
```

#### Exploratory Data Analysis
Start with the [`notebooks/exploratory_data_analysis.ipynb`](notebooks/exploratory_data_analysis.ipynb) notebook to explore the dataset structure.

In this notebook, we inspect a split of the original dataset and explore fields. We focus on event types, location fields, Id fields, tower & building types, match durations, monster kill events, champion kill & assist events, minion kills, gold earnings/spendings, items.

#### Events2Text
The [`notebooks/events2text.ipynb`](notebooks/events2text.ipynb) notebook demonstrates event to text conversion for model input with different grammars. One example of sequence is the following (only with first three minutes logged);

```bash
MIN_0
EVENT SKILL_LEVEL_UP SKILL_1 
EVENT ITEM_PURCHASED ITEM_2003 
EVENT ITEM_PURCHASED ITEM_2003 
EVENT ITEM_PURCHASED ITEM_1056 
EVENT ITEM_PURCHASED ITEM_3340 
EVENT WARD_PLACED YELLOW_TRINKET 
STATE_DIFF GOLD_DIFF_NEG_550_451 CSL_DIFF_0 CSJ_DIFF_0
MIN_1
STATE_DIFF GOLD_DIFF_0_199 CSL_DIFF_3_5 CSJ_DIFF_0
MIN_2
EVENT LEVEL_UP TO_2 
EVENT SKILL_LEVEL_UP SKILL_3 
EVENT LEVEL_UP TO_3 
EVENT SKILL_LEVEL_UP SKILL_2 
STATE_DIFF GOLD_DIFF_200_299 CSL_DIFF_9_11 CSJ_DIFF_0
```

Vocabulary is based on game related tokens and vocab for the text above is stored as `artifacts/vocab_statediff_nostate_include_items`. These files are created while preprocessing downloaded data. Events to text conversion is done in the following pipeline script;

#### Preprocess Events
To preprocess downloaded events table in a DuckDB database into text formatted table (named player_text):
```bash
uv run pipelines/preprocess_events.py --db all_region_all_rows.duckdb
```
Output saved to `all_region_all_rows.duckdb` under the new table: `player_text`. This script also creates the vocabulary json file under [artifacts/](artifacts/).

#### Masked Language Modelling
In [`notebooks/masked_language_modelling.ipynb`](notebooks/masked_language_modelling.ipynb) notebook, we do experiment with pre-training BERT model, vocabulary settings and tokenization. This is a highly-developer friendly, unstructured notebook. We've wanted to examine sequence lengths and tokenization functions most importantly.

#### Run Experiment
After downloading and preprocessing the data, we define different configurations to experiment with (hidden dim size, num of attention heads, eval steps, num of epochs etc.).
These configs are saved under `experiments/configs`.  
Naming convention for each config is the following; `{model_type}_{num_layers}_{hidden_dim}_{num_heads}`  

We do tokenize the sequences in this step and selectively collate to prevent specific tokens from being masked ("EVENT" token is not masked for instance).

To run training experiments:
```bash
uv run pipelines/run_experiment.py --config bert_L8_H512_A8.yaml
```
- **Training logs:** `experiments/training_logs/`
  - Example: `bert_L8_H512_A8.log` → BERT with 6 layers, 384 hidden dimensions, 6 attention heads 

For detailed instructions on using experiments, refer to the [Modeling Documentation](docs/language_modeling_explained.md).

#### Split Dataset Champions

Later on, we also wanted to see how the model generalizes with new champions it has not seen in training. This pipeline script splits the preprocessed database (all_regions_all_rows.duckdb) into a *train* and *test* set by champion identity.

*How:* We hold out 15 champions entirely (3 per role: ADC, Jungle, Mid, Support, Top) so we can evaluate whether learned embeddings generalise to champions the model has never seen during training.

*Run:*
```
uv run pipelines/split_dataset_champions.py
```

#### Clustering Analysis
The [`notebooks/cluster_analysis.ipynb`](notebooks/cluster_analysis.ipynb) notebook is for clustering analysis using trained models. Hidden states from language models are extracted and pooled for creating one vector embedding per champion. Everything done in this notebook is split to `pipelines/run_inference.py` and `streamlit/cluster_analysis_app.py`

### Run Inference (Create Embeddings)
After training BERT models with different configurations, we load the trained checkpoints and run inference on new batches to extract hidden states for each sequence. We then apply a pooling method (max or average), compute a single average embedding per champion, and save the resulting embeddings under `artifacts/embeddings/`.

The inference setup—such as which pooling method to use, which subset of data to process, and which model to run—is defined through config files in `experiments/inference_configs`.
Naming convention for each inference config is the following; `{model_config_name}_{pooling_method}_{data_size}`  

To run a specific pre-trained model on a specified dataset and create embeddings using hidden states:
```bash
uv run pipelines/run_inference.py --config bert_L8_H512_A8_max_100k.yaml
```
Saved embeddings are used for visualization in an interactive streamlit app.

#### Streamlit
After extraction, we try to cluster embeddings and understand how these distribute. Firstly, we do reduce embedding size from model's hidden size to 50 components (PCA step, can be changed), then we do reduce dimensionality further to 2 dimension either with t-SNE or UMAP based on choice. This streamlit application interactively manipulates embeddings and then cluster them via GMM (Gaussian Mixture Clustering)
To launch the interactive streamlit app:
```bash
uv run streamlit run streamlit/cluster_analysis_app.py
```
##### Visualization (in order):
- Scatter by position — each point is a champion, colored by its most frequent lane (ADC, Jungle, Mid, Support, Top). Shows whether the model's embeddings naturally separate champions by role.
- Scatter by cluster_id — same layout but colored by GMM cluster assignment. Comparing this with the position plot reveals how well unsupervised clusters align with known roles.
- Filter by position, color by tags — lets you isolate one or more positions and color champions by their Riot-assigned gameplay tags (Fighter, Mage, Tank, etc.). Useful for spotting sub-clusters within a role (e.g. tank supports vs enchanter supports).
- Holdout champion evaluation — if a test embedding is selected, train champions appear as semi-transparent dots and the 15 held-out test champions appear as labeled stars. Shows whether unseen champions land in the correct position cluster.

## Analysis Results

We have analyzed the results for different model sizes and different dimension reduction methods. Here are some of the results with embeddings `ds_train__bert_L8_H512_A8_v2__rows_100000__pool_avg`, and holdout embeddings `ds_test__bert_L8_H512_A8_v2__rows_100000__pool_avg`. We use UMAP for visualization. These embedddings generate the highest clustering metric results as well.

### Position-Based UMAP

![UMAP positions by champion role](references/UMAP_positions.png)
It is observed that the model differentiates between ADC, Support and Jungle roles clearly. However, the cluster with id 1 (green cluster below) consists of both some of the Top Lane champions and majority of the Mid Lane ones. We will look into why this is the case.

![UMAP cluster ids](references/UMAP_clusters.png)


### Tag-Based UMAP: Mage

![UMAP visualization for mage-tagged champions](references/UMAP_tags_MAGE.png)
It seems that although positions are different in cluster 1, this cluster mainly consists of Mage champions, and this is way embeddings are clustered together. Non-Mage Top Lane champions are separated from Mage ones and clustered in cluster id 1.

Top Lane filtered visualization for this given below.

![UMAP visualization for top lane champions with mage tags](references/UMAP_TOP_LANE_tags_MAGE.png)

### Tag-Based UMAP: Fighter
Jungle (cluster 4) and Top Lane (cluster 2) champions are clustered closely since majority of these champions are tagged as Fighter.
![UMAP visualization for fighter-tagged champions](references/UMAP_tags_FIGTHER.png)

### Jungle Subset: Mage Tags
Other detail is the separation of Jungle cluster into two distinct parts. The reason behind this is simply the distribution of Mage champions inside this lane.

![UMAP visualization for jungle champions with mage tags](references/UMAP_JUNGLE_tags_MAGE.png)

### Holdout Champion Evaluation

We see that vector embeddings created for champions unseen in training data are correctly placed close to the similar champions / same positions.
![UMAP holdout evaluation for unseen champions](references/UMAP_HOLDOUT.png)