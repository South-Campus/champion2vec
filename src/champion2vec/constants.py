from pathlib import Path

# Directory paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

DATASET_NAME = "gptilt/lol-ultimate-events-challenger-10m"


REGIONS_PKL_PATH = ARTIFACTS_DIR / "regions.pkl"

# League of Legends Data 

CHAMPIONS_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json"
ITEM_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/item.json"


# Grammar version
GRAMMAR_VERSION_V0 = "full_state_inventory"         
GRAMMAR_VERSION_V1 = "full_state_no_inventory"    