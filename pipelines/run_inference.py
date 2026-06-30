"""
Pipeline script to generate static embedding files for the cluster analysis.

This script runs batch inference on a specified database and model configuration,
applies pooling (max or average), and saves the resulting champion embeddings
to static files under experiments/embeddings/.

Usage:
    uv run pipelines/run_inference.py --config bert_small_max_10k.yaml
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import duckdb
import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

from champion2vec.clustering_utils import attention_average_pool, attention_max_pool
from champion2vec.constants import DATA_DIR, MODEL_DIR, ARTIFACTS_DIR
from champion2vec.inference_config import load_inference_config
from champion2vec.utils import (
    champion_id_to_name,
    champion_id_to_tag,
    participant_id_to_position,
)

EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"

TABLE = "player_text"


def load_data(db_path: Path, row_limit: int, random_seed: int) -> pd.DataFrame:
    # DuckDB's USING SAMPLE clause does not accept parameter placeholders for
    # row count or seed; inline them after coercing to int (safe — no injection).
    row_limit = int(row_limit)
    random_seed = int(random_seed)
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute(
        f"""
        SELECT match_id, participant_id, header, text
        FROM {TABLE}
        WHERE LENGTH(text) > 0
        USING SAMPLE {row_limit} ROWS (reservoir, {random_seed})
        """
    ).df()
    con.close()

    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df["position"] = df["participant_id"].apply(participant_id_to_position)
    df["champion_id"] = df["header"].str.extract(r"championID_(\d+)").astype(int)
    df["champion_name"] = df["champion_id"].apply(champion_id_to_name)
    return df


def load_model(model_path: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForMaskedLM.from_pretrained(str(model_path))
    model.to(device).eval()
    return tokenizer, model


def compute_embeddings(
    texts: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int,
    pooling: str,
) -> np.ndarray:
    max_len = model.config.max_position_embeddings
    pool_fn = attention_max_pool if pooling == "max" else attention_average_pool
    chunks = []
    n_batches = (len(texts) + batch_size - 1) // batch_size

    for start in tqdm(
        range(0, len(texts), batch_size), total=n_batches, desc="Computing embeddings"
    ):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            hidden = model(**encoded, output_hidden_states=True).hidden_states[-1]
            pooled = pool_fn(hidden, encoded["attention_mask"]).cpu().numpy()
            chunks.append(pooled)

    return np.vstack(chunks)


ALL_POSITIONS = ["Top Lane", "Jungle", "Mid Lane", "ADC", "Support"]


def _position_percentages(positions: pd.Series) -> dict[str, float]:
    """Return a dict of position -> percentage for all 5 positions."""
    counts = positions.value_counts()
    total = len(positions)
    return {pos: round(counts.get(pos, 0) / total * 100, 1) for pos in ALL_POSITIONS}


def average_embeddings_by_champion(
    df: pd.DataFrame, embeddings: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    if embeddings.shape[0] != len(df):
        raise ValueError("Embedding count does not match dataframe rows.")

    champion_df = df[["champion_id", "champion_name", "position"]].copy()
    champion_df["embedding"] = list(embeddings)

    champion_avg_df = (
        champion_df.groupby("champion_id")
        .agg(
            champion_name=("champion_name", "first"),
            position=("position", lambda x: x.mode().iloc[0]),
            position_pcts=("position", _position_percentages),
            embedding=("embedding", lambda x: np.mean(np.vstack(x.values), axis=0)),
        )
        .reset_index()
    )
    champion_avg_df["tags"] = champion_avg_df["champion_id"].apply(champion_id_to_tag)

    # Expand position percentages into separate columns
    for pos in ALL_POSITIONS:
        col = f"pct_{pos}"
        champion_avg_df[col] = champion_avg_df["position_pcts"].apply(
            lambda d, p=pos: d[p]
        )
    champion_avg_df = champion_avg_df.drop(columns=["position_pcts"])

    champion_embeddings = np.vstack(champion_avg_df["embedding"].values)
    return champion_avg_df, champion_embeddings


def save_embeddings(
    output_dir: Path,
    champion_df: pd.DataFrame,
    embeddings: np.ndarray,
    cfg,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "embeddings.npy", embeddings)

    meta_df = champion_df.drop(columns=["embedding"], errors="ignore")
    meta_df.to_parquet(output_dir / "champion_metadata.parquet", index=False)

    summary = {
        "created_at": datetime.now().isoformat(),
        "n_champions": len(champion_df),
        "embedding_dim": embeddings.shape[1],
        "db_name": cfg.db_name,
        "model_name": cfg.model_name,
        "row_limit": cfg.row_limit,
        "pooling": cfg.pooling,
        "batch_size": cfg.batch_size,
        "random_seed": cfg.random_seed,
    }
    with open(output_dir / "summary.yaml", "w") as f:
        yaml.dump(summary, f, default_flow_style=False)

    print(f"Saved embeddings to: {output_dir}")


def run_inference(cfg, output_name: str) -> Path:
    db_path = DATA_DIR / f"{cfg.db_name}.duckdb"
    model_path = MODEL_DIR / cfg.model_name

    if not db_path.exists():
        raise ValueError(f"Database not found: {db_path}")
    if not model_path.exists():
        raise ValueError(f"Model not found: {model_path}")

    print(f"Database: {db_path}")
    print(f"Model: {model_path}")
    print(f"Row limit: {cfg.row_limit}")
    print(f"Pooling: {cfg.pooling}")

    print("\nLoading data...")
    df = load_data(db_path, cfg.row_limit, cfg.random_seed)
    print(f"Loaded {len(df)} rows")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"\nLoading model on {device}...")
    tokenizer, model = load_model(model_path, device)

    print("\nComputing embeddings...")
    row_embeddings = compute_embeddings(
        df["text"].tolist(),
        tokenizer,
        model,
        device,
        cfg.batch_size,
        cfg.pooling,
    )
    print(f"Row embeddings shape: {row_embeddings.shape}")

    print("\nAveraging embeddings by champion...")
    champion_df, champion_embeddings = average_embeddings_by_champion(
        df, row_embeddings
    )
    print(f"Champion embeddings shape: {champion_embeddings.shape}")
    print(f"Unique champions: {len(champion_df)}")

    output_dir = EMBEDDINGS_DIR / output_name
    save_embeddings(output_dir, champion_df, champion_embeddings, cfg)

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Generate static embedding files for cluster analysis"
    )
    parser.add_argument(
        "--config",
        required=True,
    )
    args = parser.parse_args()

    cfg, output_name = load_inference_config(args.config)
    output_dir = run_inference(cfg, output_name)
    print(f"\nInference complete. Output: {output_dir}")


if __name__ == "__main__":
    main()
