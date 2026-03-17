import os
from pathlib import Path

# Directory paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = PROJECT_ROOT / "artifacts" / "runs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "gptilt/lol-ultimate-events-challenger-10m"


REGIONS_PKL_PATH = ARTIFACTS_DIR / "regions.pkl"

# League of Legends Data 

CHAMPIONS_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json"
ITEM_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/item.json"
