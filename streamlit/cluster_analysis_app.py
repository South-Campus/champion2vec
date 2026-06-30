"""Streamlit app for Champion2Vec cluster analysis using precomputed embeddings."""

import os
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from champion2vec.clustering_utils import (
    apply_gmm,
    apply_pca,
    apply_tsne,
    apply_umap,
    compute_and_report_clustering_metrics,
)
from champion2vec.constants import ARTIFACTS_DIR

SEED = 42
EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"


def _discover_embeddings() -> dict[str, Path]:
    """Discover available precomputed embedding directories."""
    if not EMBEDDINGS_DIR.exists():
        return {}
    return {
        p.name: p
        for p in sorted(EMBEDDINGS_DIR.iterdir())
        if p.is_dir() and (p / "embeddings.npy").exists()
    }


@st.cache_data(show_spinner=False)
def _load_embeddings(embedding_dir: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Load precomputed embeddings and metadata."""
    path = Path(embedding_dir)
    embeddings = np.load(path / "embeddings.npy")
    champion_df = pd.read_parquet(path / "champion_metadata.parquet")

    # Convert tags lists to comma-separated strings for plotly compatibility
    if "tags" in champion_df.columns:
        champion_df["tags"] = champion_df["tags"].apply(
            lambda x: ", ".join(x)
            if isinstance(x, (list, tuple, np.ndarray))
            else str(x)
        )

    with open(path / "summary.yaml") as f:
        summary = yaml.safe_load(f)

    return champion_df, embeddings, summary


def _scatter(df, color_by, title, x_label="Dim 1", y_label="Dim 2"):
    if color_by not in df.columns:
        raise ValueError(f"Column '{color_by}' does not exist in the dataframe.")

    plot_df = df.copy()

    def _format_list_like(value):
        if isinstance(value, (list, tuple, set)):
            return ", ".join(map(str, value))
        return value

    if "tags" in plot_df.columns:
        plot_df["tags"] = plot_df["tags"].apply(_format_list_like)
    plot_df[color_by] = plot_df[color_by].apply(_format_list_like)

    if color_by == "cluster_id":
        plot_df["cluster_id"] = plot_df["cluster_id"].astype(str)
        sorted_clusters = sorted(plot_df["cluster_id"].unique(), key=lambda x: int(x))
    else:
        sorted_clusters = None

    # Format position percentage columns for hover display
    pct_cols = [c for c in plot_df.columns if c.startswith("pct_")]
    for col in pct_cols:
        label = col.replace("pct_", "") + " %"
        plot_df[label] = plot_df[col].apply(lambda v: f"{v:.1f}%")

    hover_data = {
        c: True
        for c in ("cluster_id", "position", "role", "tags", "champion_name")
        if c in plot_df.columns
    }
    # Add position percentage labels to hover
    for col in pct_cols:
        label = col.replace("pct_", "") + " %"
        hover_data[label] = True
    hover_data["x"] = ":.4f"
    hover_data["y"] = ":.4f"

    # Pin "Other" to black so it's always consistent
    unique_vals = plot_df[color_by].unique()
    color_map = {}
    if "Other" in unique_vals:
        color_map["Other"] = "black"

    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        color=color_by,
        hover_data=hover_data,
        title=title,
        color_discrete_sequence=px.colors.qualitative.Bold,
        color_discrete_map=color_map,
        category_orders={color_by: sorted_clusters}
        if sorted_clusters is not None
        else {},
    )

    fig.update_traces(
        marker=dict(size=10, opacity=0.85, line=dict(width=0.5, color="white")),
    )

    fig.update_layout(
        width=1500,
        height=950,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", family="Arial, sans-serif", size=13),
        title=dict(
            font=dict(size=18, color="black"),
            x=0.05,
        ),
        legend=dict(
            title=dict(font=dict(color="black", size=13)),
            font=dict(color="black", size=12),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.25)",
            borderwidth=1,
        ),
        margin=dict(l=70, r=40, t=70, b=70),
    )

    _axis_style = dict(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.10)",
        gridwidth=1,
        griddash="dot",
        nticks=14,
        zeroline=False,
        showline=True,
        linecolor="rgba(0,0,0,0.4)",
        linewidth=1.5,
        ticks="outside",
        tickcolor="black",
        tickfont=dict(color="black", size=12),
        title_font=dict(color="black", size=13),
        mirror=False,
    )

    fig.update_xaxes(**_axis_style, title_text=x_label)
    fig.update_yaxes(**_axis_style, title_text=y_label)

    return fig


def main():
    st.set_page_config(page_title="Champion2Vec Cluster Explorer", layout="wide")
    # Widen sidebar to show full embedding names
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            min-width: 600px;
        }
        [data-testid="stSidebar"][aria-expanded="false"] {
            min-width: 0px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Champion2Vec Cluster Explorer")
    st.info(
        "Select precomputed embeddings to analyze. Embeddings are generated using `pipelines/run_inference.py` "
        "with a specific database, model, row limit, and pooling method. "
        "Each champion has a unique embedding averaged from all matching rows. "
    )
    st.info(
        "For this analysis, each champion is assigned a single position label based on its most frequent position. "
        "This is a simplification and does not fully reflect how League of Legends works in practice. "
        "Clusters are evaluated against these position labels rather than champion tags, which are not used in numerical metrics. "
        "However, the training tags can still be used for further analysis of champion playstyles. "
        "A deeper analysis can be conducted based on tags and t-SNE positions instead of specific cluster assignments."
    )

    embeddings_dict = _discover_embeddings()

    with st.sidebar:
        st.header("Settings")
        train_options = [k for k in embeddings_dict if not k.startswith("ds_test")]
        test_options = [k for k in embeddings_dict if k.startswith("ds_test")]

        if not train_options:
            st.warning(
                "No precomputed embeddings found. Run `uv run pipelines/run_inference.py --config <config.yaml>` to generate embeddings."
            )
            embedding_name = None
        else:
            embedding_name = st.selectbox("Embedding", train_options)

        st.subheader("Holdout Test")
        test_embedding_name = st.selectbox(
            "Test embedding (optional)",
            ["None"] + test_options,
            key="test_embed",
        )
        if test_embedding_name == "None":
            test_embedding_name = None

        pca_n = st.slider("PCA components", 2, 512, 50)
        reduction_method = st.radio(
            "Dimensionality reduction", ["t-SNE", "UMAP"], horizontal=True
        )
        run = st.button("Run Analysis", type="primary")

    if run:
        if not embedding_name or embedding_name not in embeddings_dict:
            st.error("Select a valid embedding.")
            return

        embedding_path = embeddings_dict[embedding_name]

        with st.spinner("Loading embeddings…"):
            champion_df, embeddings, summary = _load_embeddings(str(embedding_path))

        st.success(
            f"Loaded embeddings: {summary['n_champions']} champions, "
            f"dim={summary['embedding_dim']}, pooling={summary['pooling']}, "
            f"rows={summary['row_limit']}"
        )

        gmm_n = champion_df["position"].nunique()
        with st.spinner("Clustering…"):
            pca_out = apply_pca(embeddings, n_components=pca_n, random_seed=SEED)
            if reduction_method == "UMAP":
                reduction_out = apply_umap(embeddings, n_components=2, random_seed=SEED)
            else:
                reduction_out = apply_tsne(embeddings, n_components=2, random_seed=SEED)
            clusters = apply_gmm(embeddings, n_components=gmm_n, random_seed=SEED)
            with st.spinner("Computing clustering metrics…"):
                metric_payload = compute_and_report_clustering_metrics(
                    clusters, champion_df["position"], f"{summary['pooling']}_position"
                )
                contingency_table = metric_payload.get(
                    "cluster_position_contingency",
                    metric_payload.get("cluster_role_contingency"),
                )
                metrics = {
                    k: v
                    for k, v in metric_payload.items()
                    if k
                    not in {"cluster_position_contingency", "cluster_role_contingency"}
                }

        base_cols = ["champion_id", "champion_name", "position", "tags"]
        pct_cols = [c for c in champion_df.columns if c.startswith("pct_")]
        result_df = champion_df[base_cols + pct_cols].copy()
        result_df["cluster_id"] = clusters
        result_df["x"] = reduction_out[:, 0].astype(np.float64)
        result_df["y"] = reduction_out[:, 1].astype(np.float64)

        # Load test embeddings if selected
        test_data = None
        if test_embedding_name and test_embedding_name in embeddings_dict:
            with st.spinner("Loading test embeddings…"):
                test_df, test_embeds, _ = _load_embeddings(
                    str(embeddings_dict[test_embedding_name])
                )

            # Run t-SNE/UMAP on combined train+test embeddings
            combined_embeds = np.vstack([embeddings, test_embeds])
            with st.spinner("Computing combined reduction for holdout plot…"):
                if reduction_method == "UMAP":
                    combined_reduction = apply_umap(
                        combined_embeds, n_components=2, random_seed=SEED
                    )
                else:
                    combined_reduction = apply_tsne(
                        combined_embeds, n_components=2, random_seed=SEED
                    )

            n_train = len(embeddings)
            base_test_cols = ["champion_id", "champion_name", "position", "tags"]
            test_pct_cols = [c for c in test_df.columns if c.startswith("pct_")]
            test_result_df = test_df[base_test_cols + test_pct_cols].copy()
            test_result_df["x"] = combined_reduction[n_train:, 0].astype(np.float64)
            test_result_df["y"] = combined_reduction[n_train:, 1].astype(np.float64)
            test_result_df["split"] = "test"

            train_combined_df = result_df.copy()
            train_combined_df["x"] = combined_reduction[:n_train, 0].astype(np.float64)
            train_combined_df["y"] = combined_reduction[:n_train, 1].astype(np.float64)
            train_combined_df["split"] = "train"

            test_data = dict(
                train_df=train_combined_df,
                test_df=test_result_df,
                n_test=len(test_embeds),
            )

        st.session_state["results"] = dict(
            df=result_df,
            metrics=metrics,
            contingency_table=contingency_table,
            pooling=summary["pooling"],
            gmm_n=gmm_n,
            pca_shape=pca_out.shape,
            reduction_method=reduction_method,
            summary=summary,
            test_data=test_data,
        )

    # --- Display results ---
    res = st.session_state.get("results")
    if not res:
        st.info("Configure and click **Run Analysis**.")
        return

    cols = st.columns(4)
    cols[0].metric("Champions", len(res["df"]))
    cols[1].metric("Pooling", res["pooling"])
    cols[2].metric("Cluster basis", "position")
    cols[3].metric("GMM clusters", res["gmm_n"])

    metrics_df = pd.DataFrame([res["metrics"]])
    st.dataframe(
        metrics_df.style.format(
            {
                "best_mapped_accuracy": "{:.1%}",
                "purity": "{:.1%}",
                "ari": "{:.2f}",
            }
        ),
        use_container_width=True,
    )
    contingency_table = res.get("contingency_table")
    if isinstance(contingency_table, pd.DataFrame):
        st.subheader("Cluster × Position Contingency Table")
        st.dataframe(contingency_table, use_container_width=True)
    st.markdown(
        """
        **Metric Guide**

        - **`best_mapped_accuracy`** ∈ [0, 1]: Finds the optimal one-to-one assignment between predicted clusters and true positions via exhaustive permutation over cluster labels (feasible because GMM uses five components), then reports accuracy.
          Avoids penalizing arbitrary cluster numbering (e.g., cluster 0 vs cluster 5 for the same position). 
          Higher is better; 1.0 means perfect cluster-to-position alignment.

        - **`purity`** ∈ [0, 1]: Measures cluster homogeneity by assigning each cluster to its majority position and counting correctly assigned samples. 
          Computes: `(# samples in cluster matching majority position) / (total samples)`. 
          Higher is better, but increases trivially as number of clusters increases (one-point clusters give purity = 1).

        - **`ari`** ∈ [-1, 1]: Adjusted Rand Index measures pairwise agreement between cluster assignments and true positions, adjusted for chance.
          0 means random-level agreement; 1 is perfect; negative values indicate worse-than-random clustering. 
          More robust than purity since it accounts for random clustering baseline.
        """
    )

    method = res.get("reduction_method", "t-SNE")
    for color in ("position", "cluster_id"):
        st.plotly_chart(
            _scatter(
                res["df"],
                color,
                f"{method} by {color}",
                x_label=f"{method} 1",
                y_label=f"{method} 2",
            ),
            use_container_width=False,
        )

    # --- Filter by position, color by tag ---
    st.subheader("Filter by position, color by tags")

    # Extract all unique individual tags
    all_tags = set()
    if "tags" in res["df"].columns:
        for tags_str in res["df"]["tags"].dropna():
            for tag in str(tags_str).split(", "):
                tag = tag.strip()
                if tag:
                    all_tags.add(tag)
    all_tags = sorted(all_tags)

    all_positions = (
        sorted(res["df"]["position"].unique())
        if "position" in res["df"].columns
        else []
    )
    filter_positions = st.multiselect(
        "Filter positions (empty = all)", all_positions, key="pos_filter"
    )

    filtered_df = (
        res["df"]
        if not filter_positions
        else res["df"][res["df"]["position"].isin(filter_positions)]
    )

    if filtered_df.empty:
        st.warning("No champions match the selected positions.")
    else:
        selected_tags_pos = st.multiselect("Color by tags", all_tags, key="tags_by_pos")
        if not selected_tags_pos:
            color_col = "tags"
            title_suffix = "tags"
            plot_df = filtered_df
        else:
            plot_df = filtered_df.copy()
            plot_df["tag_filter"] = plot_df["tags"].apply(
                lambda t: ", ".join(
                    tag for tag in selected_tags_pos if tag in str(t).split(", ")
                )
                or "Other"
            )
            color_col = "tag_filter"
            title_suffix = " / ".join(selected_tags_pos)

        pos_label = (
            " + ".join(filter_positions) if filter_positions else "All positions"
        )
        st.plotly_chart(
            _scatter(
                plot_df,
                color_col,
                f"{method} — {pos_label} — {title_suffix}",
                x_label=f"{method} 1",
                y_label=f"{method} 2",
            ),
            use_container_width=False,
        )

    # --- Holdout test visualization ---
    test_data = res.get("test_data")
    if test_data is not None:
        st.subheader("Holdout Champion Evaluation")
        st.info(
            f"Train: {len(test_data['train_df'])} champions (dots) — "
            f"Test: {test_data['n_test']} held-out champions (stars). "
            f"Dimensionality reduction was computed on all champions jointly."
        )

        train_df = test_data["train_df"]
        test_df = test_data["test_df"]

        # Build a combined position color map
        all_pos = sorted(
            set(train_df["position"].unique()) | set(test_df["position"].unique())
        )
        palette = px.colors.qualitative.Bold
        pos_colors = {pos: palette[i % len(palette)] for i, pos in enumerate(all_pos)}

        fig = go.Figure()

        # Train points — dots, semi-transparent (one legend entry per position)
        for pos in all_pos:
            subset = train_df[train_df["position"] == pos]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset["x"],
                    y=subset["y"],
                    mode="markers",
                    name=pos,
                    legendgroup=pos,
                    marker=dict(
                        size=9,
                        opacity=0.5,
                        color=pos_colors[pos],
                        line=dict(width=0.5, color="white"),
                    ),
                    hovertext=subset["champion_name"],
                    hoverinfo="text",
                )
            )

        # Test points — stars, fully opaque, larger (same legend group, no extra entry)
        for pos in all_pos:
            subset = test_df[test_df["position"] == pos]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset["x"],
                    y=subset["y"],
                    mode="markers+text",
                    name=pos,
                    legendgroup=pos,
                    showlegend=False,
                    marker=dict(
                        size=16,
                        opacity=1.0,
                        color=pos_colors[pos],
                        symbol="star",
                        line=dict(width=1, color="black"),
                    ),
                    text=subset["champion_name"],
                    textposition="top center",
                    textfont=dict(size=10, color="black"),
                    hovertext=subset["champion_name"],
                    hoverinfo="text",
                )
            )

        fig.update_layout(
            title=f"{method} — Train vs Holdout Champions (by position)",
            width=1500,
            height=950,
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(color="black", family="Arial, sans-serif", size=13),
            legend=dict(
                bgcolor="rgba(255,255,255,0.9)",
                bordercolor="rgba(0,0,0,0.25)",
                borderwidth=1,
                font=dict(color="black", size=13),
            ),
            xaxis=dict(
                title=f"{method} 1",
                showgrid=True,
                gridcolor="rgba(0,0,0,0.10)",
                griddash="dot",
                zeroline=False,
            ),
            yaxis=dict(
                title=f"{method} 2",
                showgrid=True,
                gridcolor="rgba(0,0,0,0.10)",
                griddash="dot",
                zeroline=False,
            ),
        )
        st.plotly_chart(fig, use_container_width=False)


if __name__ == "__main__":
    main()
