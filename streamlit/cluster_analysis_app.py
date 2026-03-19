"""Streamlit app for Champion2Vec cluster analysis."""

import os
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from champion2vec.clustering_utils import (
    attention_average_pool,
    attention_max_pool,
    apply_gmm,
    apply_pca,
    apply_tsne,
    compute_and_report_clustering_metrics,
)
from champion2vec.utils import (
    champion_id_to_name,
    champion_id_to_tag,
    participant_id_to_position,
)
from champion2vec.constants import DATA_DIR, MODEL_DIR

SEED = 42
TABLE = "player_text"


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_max_input_length(model) -> int:
    max_pos = model.config.max_position_embeddings
    return max_pos - 2 if model.config.model_type == "longformer" else max_pos


def _discover_databases() -> dict[str, Path]:
    return {p.stem: p for p in sorted(DATA_DIR.glob("*.duckdb"))}


def _discover_models() -> dict[str, Path]:
    if not MODEL_DIR.exists():
        return {}
    return {
        p.name: p for p in sorted(MODEL_DIR.iterdir()) if (p / "config.json").exists()
    }


@st.cache_data(show_spinner=False)
def _load_data(db_path: str, row_limit: int) -> pd.DataFrame:
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute(
        f"SELECT match_id, participant_id, header, text FROM {TABLE} LIMIT ?",
        [row_limit],
    ).df()
    con.close()

    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df["position"] = df["participant_id"].apply(participant_id_to_position)
    df["champion_id"] = df["header"].apply(lambda h: int(h.split()[2].split("_")[1]))
    df["champion_name"] = df["champion_id"].apply(champion_id_to_name)
    return df


@st.cache_data(show_spinner=False)
def _get_player_text_row_count(db_path: str) -> int | None:
    con = duckdb.connect(db_path, read_only=True)
    tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    if TABLE not in tables:
        con.close()
        return None
    total_rows = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    con.close()
    return int(total_rows)


@st.cache_resource(show_spinner=False)
def _load_model(model_path: str, device_type: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForMaskedLM.from_pretrained(model_path)
    model.to(torch.device(device_type)).eval()
    return tokenizer, model


def _compute_embeddings(
    texts, tokenizer, model, device, batch_size, pooling
) -> np.ndarray:
    max_len = _get_max_input_length(model)
    pool_fn = attention_max_pool if pooling == "max" else attention_average_pool
    chunks = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    progress = st.progress(0)
    status = st.empty()

    for i, start in enumerate(range(0, len(texts), batch_size)):
        encoded = tokenizer(
            texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            hidden = model(**encoded, output_hidden_states=True).hidden_states[-1]
            chunks.append(pool_fn(hidden, encoded["attention_mask"]).cpu().numpy())

        progress.progress((i + 1) / n_batches)
        status.caption(f"Batch {i + 1} / {n_batches}")

    progress.empty()
    status.empty()
    return np.vstack(chunks)


def _average_embeddings_by_champion(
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
            embedding=("embedding", lambda x: np.mean(np.vstack(x.values), axis=0)),
        )
        .reset_index()
    )
    champion_avg_df["tags"] = champion_avg_df["champion_id"].apply(champion_id_to_tag)

    champion_embeddings = np.vstack(champion_avg_df["embedding"].values)
    return champion_avg_df, champion_embeddings


def _scatter(df, color_by, title):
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

    hover_data = {
        c: True
        for c in ("cluster_id", "position", "role", "tags", "champion_name")
        if c in plot_df.columns
    }
    hover_data["tsne_x"] = ":.4f"
    hover_data["tsne_y"] = ":.4f"

    fig = px.scatter(
        plot_df,
        x="tsne_x",
        y="tsne_y",
        color=color_by,
        hover_data=hover_data,
        title=title,
        color_discrete_sequence=px.colors.qualitative.Bold,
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

    fig.update_xaxes(**_axis_style, title_text="t-SNE 1")
    fig.update_yaxes(**_axis_style, title_text="t-SNE 2")

    return fig


def main():
    st.set_page_config(page_title="Champion2Vec Cluster Explorer", layout="wide")
    st.title("Champion2Vec Cluster Explorer")
    st.info(
        "Choose a database and a pretrained model for inference, then adjust the row sampling and PCA settings. "
        "Pooling (max or average) produces one vector per text, and these vectors are then averaged by champion ID "
        "to create a unique representation for each champion. "
    )
    st.info(
        "For this analysis, each champion is assigned a single position label based on its most frequent position. "
        "This is a simplification and does not fully reflect how League of Legends works in practice. "
        "Clusters are evaluated against these position labels rather than champion tags, which are not used in numerical metrics."
        "However, the training tags can still be used for further analysis of champion playstyles."
        "A deeper analysis can be conducted based on tags and t-SNE positions instead of specific cluster assignments."
    )

    databases = _discover_databases()
    models = _discover_models()

    with st.sidebar:
        st.header("Settings")
        db_name = st.selectbox(
            "Database", list(databases) or ["(no .duckdb files found)"]
        )
        model_name = st.selectbox("Model", list(models) or ["(no models found)"])
        total_rows = (
            _get_player_text_row_count(str(databases[db_name]))
            if db_name in databases
            else 0
        )
        if total_rows is None:
            st.warning(
                f"No `{TABLE}` table found in the selected database. Please choose a database with processed data."
            )
            total_rows = 0
        else:
            st.caption(f"Total `{TABLE}` rows: {total_rows:,}")
        row_min = 0 if total_rows == 0 else 1
        row_default = min(5000, total_rows)
        if total_rows == 0:
            st.slider("Row limit", 0, 1, 0, disabled=True)
            row_limit = 0
        else:
            row_limit = st.slider("Row limit", row_min, total_rows, row_default)
        pca_n = st.slider("PCA components", 2, 512, 50)
        batch_size = st.number_input("Batch size", 1, 256, 16)
        pooling = st.radio("Pooling", ["max", "average"], horizontal=True)
        run = st.button("Run Analysis", type="primary")

    if run:
        if db_name not in databases or model_name not in models:
            st.error("Select a valid database and model.")
            return
        if row_limit <= 0:
            st.error(f"No rows available in `{TABLE}` for the selected database.")
            return

        db_path, model_path = str(databases[db_name]), str(models[model_name])

        with st.spinner("Loading data…"):
            df = _load_data(db_path, row_limit)

        device = _get_device()
        with st.spinner(f"Loading model on {device}…"):
            tokenizer, model = _load_model(model_path, device.type)

        with st.spinner("Computing embeddings…"):
            row_embeddings = _compute_embeddings(
                df["text"].tolist(), tokenizer, model, device, batch_size, pooling
            )

        with st.spinner("Finalizing champion embeddings…"):
            champion_df, embeddings = _average_embeddings_by_champion(
                df, row_embeddings
            )

        gmm_n = champion_df["position"].nunique()
        with st.spinner("Clustering…"):
            pca_out = apply_pca(embeddings, n_components=pca_n, random_seed=SEED)
            tsne_out = apply_tsne(embeddings, n_components=2, random_seed=SEED)
            clusters = apply_gmm(embeddings, n_components=gmm_n, random_seed=SEED)
            with st.spinner("Computing clustering metrics…"):
                metric_payload = compute_and_report_clustering_metrics(
                    clusters, champion_df["position"], f"{pooling}_position"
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

        result_df = champion_df[
            ["champion_id", "champion_name", "position", "tags"]
        ].copy()
        result_df["cluster_id"] = clusters
        result_df["tsne_x"] = tsne_out[:, 0].astype(np.float64)
        result_df["tsne_y"] = tsne_out[:, 1].astype(np.float64)

        st.session_state["results"] = dict(
            df=result_df,
            metrics=metrics,
            contingency_table=contingency_table,
            pooling=pooling,
            gmm_n=gmm_n,
            pca_shape=pca_out.shape,
            tsne_shape=tsne_out.shape,
        )

    # --- Display results ---
    res = st.session_state.get("results")
    if not res:
        st.info("Configure and click **Run Analysis**.")
        return

    cols = st.columns(4)
    cols[0].metric("Rows", len(res["df"]))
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

        - **`best_mapped_accuracy`** ∈ [0, 1]: Finds the optimal one-to-one assignment between predicted clusters and true positions using the Hungarian algorithm, then reports accuracy. 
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

    for color in ("position", "cluster_id", "tags"):
        st.plotly_chart(
            _scatter(res["df"], color, f"t-SNE by {color}"),
            use_container_width=False,
        )


if __name__ == "__main__":
    main()
