from pathlib import Path

# League of Legends Data 
CHAMPIONS_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json"
ITEM_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/item.json"

# Paths (relative to project root)
ARTIFACTS_DIR = Path("artifacts")
REGIONS_PKL_PATH = ARTIFACTS_DIR / "regions.pkl"