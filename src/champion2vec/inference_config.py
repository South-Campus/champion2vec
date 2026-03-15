from dataclasses import dataclass
from pathlib import Path

from champion2vec.constants import ARTIFACTS_DIR, DATA_DIR


@dataclass(frozen=True)
class InferenceConfig:
    db_path: Path
    table_name: str
    model_path: Path    

    batch_size: int
    random_seed: int

    pca_components: int
    tsne_components: int    
    gmm_components: int


DEFAULT_INFERENCE_CONFIG = InferenceConfig(
    db_path=DATA_DIR / "test_region_americas_all_rows.duckdb",
    table_name="player_text",
    model_path=ARTIFACTS_DIR / "runs" / "bert_small_len1024",    
    batch_size=16,
    random_seed=42,
    pca_components=50,
    tsne_components=2,    
    gmm_components=5,
)
