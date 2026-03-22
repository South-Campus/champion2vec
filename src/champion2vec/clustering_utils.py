"""Reusable clustering utilities for embedding analysis."""

import itertools

import numpy as np
import pandas as pd
import torch
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
import umap


def attention_max_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Max-pool over token embeddings, ignoring padding positions. -- USED IN THE PAPER --

    Args:
        last_hidden_state: (batch, seq_len, hidden_dim) from the final transformer layer.
        attention_mask: (batch, seq_len) with 1 for real tokens and 0 for padding.
    """
    mask = attention_mask.unsqueeze(-1).bool()  # (batch, seq_len, 1)
    masked = last_hidden_state.masked_fill(
        ~mask, float("-inf")
    )  # (batch, seq_len, hidden_dim)
    pooled = masked.max(dim=1).values  # (batch, hidden_dim)
    pooled = torch.where(
        torch.isfinite(pooled), pooled, torch.zeros_like(pooled)
    )  # (batch, hidden_dim)
    return pooled


def attention_average_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Average-pool over token embeddings, ignoring padding positions.

    Args:
        last_hidden_state: (batch, seq_len, hidden_dim) from the final transformer layer.
        attention_mask: (batch, seq_len) with 1 for real tokens and 0 for padding.
                        For Longformer, may contain 2 for global attention — treated as 1.
    """
    mask = (
        (attention_mask > 0).unsqueeze(-1).float()
    )  # (batch, seq_len, 1) — binary 0/1
    masked = last_hidden_state * mask  # (batch, seq_len, hidden_dim)
    sum_embeddings = masked.sum(dim=1)  # (batch, hidden_dim)
    token_counts = mask.sum(dim=1).clamp(min=1)  # (batch, 1)
    return sum_embeddings / token_counts  # (batch, hidden_dim)


def apply_pca(
    embeddings: np.ndarray, n_components: int = 50, random_seed: int = 42
) -> np.ndarray:
    """Reduce dimensionality with PCA. Clamps n_components to data limits."""
    n_components = min(n_components, embeddings.shape[0], embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=random_seed)
    output = pca.fit_transform(embeddings)
    print(
        f"PCA: ({embeddings.shape[1]},) → ({n_components},)  |  explained variance: {pca.explained_variance_ratio_.sum():.2%}"
    )
    return output


def apply_tsne(
    embeddings: np.ndarray, n_components: int = 2, random_seed: int = 42
) -> np.ndarray:
    """Project embeddings into low-dimensional space with t-SNE."""
    tsne = TSNE(n_components=n_components, random_state=random_seed)
    output = tsne.fit_transform(embeddings)
    print(f"t-SNE: ({embeddings.shape[1]},) → ({n_components},)")
    return output


def apply_umap(
    embeddings: np.ndarray, n_components: int = 2, random_seed: int = 42
) -> np.ndarray:
    """Project embeddings into low-dimensional space with UMAP."""
    reducer = umap.UMAP(n_components=n_components, random_state=random_seed)
    output = reducer.fit_transform(embeddings)
    print(f"UMAP: ({embeddings.shape[1]},) → ({n_components},)")
    return output


def apply_gmm(
    embeddings: np.ndarray, n_components: int = 5, random_seed: int = 42
) -> np.ndarray:
    """Cluster embeddings with Gaussian Mixture Model."""
    gmm = GaussianMixture(n_components=n_components, random_state=random_seed)
    cluster_ids = gmm.fit_predict(embeddings)
    print(f"GMM: {n_components} clusters  |  unique: {np.unique(cluster_ids)}")
    return cluster_ids


def compute_and_report_clustering_metrics(
    cluster_ids: np.ndarray,
    real_cluster_series: pd.Series,
    label: str,
):
    """Print alignment metrics between cluster IDs and a reference label series."""
    real_cluster_series = pd.Series(real_cluster_series).astype(str).rename("position")
    cluster_series = pd.Series(cluster_ids, name="cluster_id")
    real_clusters = sorted(real_cluster_series.unique().tolist())

    real_cluster_to_idx = {name: idx for idx, name in enumerate(real_clusters)}
    y_true = real_cluster_series.map(real_cluster_to_idx).to_numpy()
    contingency_table = (
        pd.crosstab(cluster_series, real_cluster_series)
        .reindex(columns=real_clusters, fill_value=0)
        .sort_index()
    )
    contingency_table.index.name = "cluster_id"
    contingency_table.columns.name = "position"

    confusion = contingency_table.to_numpy(dtype=int)
    n_components = confusion.shape[0]

    purity = confusion.max(axis=1).sum() / len(y_true)
    best_matches = 0

    if n_components <= len(real_clusters):
        for perm in itertools.permutations(range(len(real_clusters)), n_components):
            score = sum(
                confusion[cluster_idx, label_idx]
                for cluster_idx, label_idx in enumerate(perm)
            )
            best_matches = max(best_matches, score)
    else:
        for perm in itertools.permutations(range(n_components), len(real_clusters)):
            score = sum(
                confusion[cluster_idx, label_idx]
                for label_idx, cluster_idx in enumerate(perm)
            )
            best_matches = max(best_matches, score)

    best_mapped_accuracy = best_matches / len(y_true)
    ari = adjusted_rand_score(y_true, cluster_ids)
    metrics = {
        "label": label,
        "best_mapped_accuracy": best_mapped_accuracy,
        "purity": purity,
        "ari": ari,
        "cluster_position_contingency": contingency_table,
        "cluster_role_contingency": contingency_table,
    }

    print(
        f"[{label}] best_mapped_accuracy={best_mapped_accuracy:.2%} | "
        f"purity={purity:.2%} | ARI={ari:.4f}"
    )
    print("Cluster × position contingency table:")
    print(contingency_table.to_string())
    return metrics


def plot_clusters(
    cluster_df: pd.DataFrame,
    color_by: str = "position",
    subset_of_selections: list[str] | None = None,
):
    """Visualize clusters with t-SNE colored by position."""
    if color_by not in cluster_df.columns:
        raise ValueError(f"Column '{color_by}' does not exist in the dataframe.")

    plot_df = cluster_df.copy()

    def _format_list_like(value):
        if isinstance(value, (list, tuple, set)):
            return ", ".join(map(str, value))
        return value

    if "tags" in plot_df.columns:
        plot_df["tags"] = plot_df["tags"].apply(_format_list_like)
    plot_df[color_by] = plot_df[color_by].apply(_format_list_like)
    plot_df = (
        plot_df[plot_df[color_by].isin(subset_of_selections)]
        if subset_of_selections
        else plot_df
    )

    plot_df["cluster_id"] = plot_df["cluster_id"].astype(str)
    hover_fields = ["cluster_id", "champion_name"]
    if "position" in plot_df.columns:
        hover_fields.insert(1, "position")
    elif "role" in plot_df.columns:
        hover_fields.insert(1, "role")

    fig = px.scatter(
        plot_df,
        x="tsne_x",
        y="tsne_y",
        color=color_by,
        hover_data=hover_fields,
        title=f"t-SNE Clusters Colored by {color_by.replace('_', ' ').title()}",
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(width=900, height=650)
    fig.show()
