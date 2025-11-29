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

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- `uv` package manager ([installation guide](https://github.com/astral-sh/uv))

### Virtual Environment Setup

1. **Clone the repository**:
   ```sh
   git clone https://github.com/yourusername/champion2vec.git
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

4. **Launch Jupyter Notebook** (for exploratory analysis):
   ```sh
   jupyter notebook
   ```
   Then open [exploratory_data_analysis.ipynb.ipynb](exploratory_data_analysis.ipynb.ipynb) to explore the dataset.

### Deactivating the Virtual Environment

When you're done working, deactivate the virtual environment:
```sh
deactivate
```

## Project Structure

```
champion2vec/
├── .gitignore
├── README.md
├── requirements.txt
└── data_analysis.ipynb    # Exploratory data analysis notebook
```

## Mapping

How to create regions and use the saved location mapping to understand user locations?

`uv run -m mapping.build_regions`
it saves the regions as regions.pkl

## Usage

Refer to [exploratory_data_analysis.ipynb](exploratory_data_analysis.ipynb) for initial data exploration. The notebook demonstrates how to:
- Load the dataset in streaming mode
- Inspect event types and column structure
- Prepare data for tokenization and modeling

## License

TBD

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.
