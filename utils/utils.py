from datasets import load_dataset
import duckdb
import pyarrow as pa
import os
from tqdm import tqdm
import requests

CHAMPIONS_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json"

def stream_to_duckdb(db_path, split="train_region_americas", cols = None, rows=1_000_000, batch_size=100_000):

    if db_path is not None:
        db_path = "data/" + db_path + ".duckdb"
    else:
        db_path = "data/" + split + "_" + str(len(cols) if cols is not None else "all") + "_" + str(rows) + ".duckdb"
    
    os.makedirs("data", exist_ok=True)

    ds = load_dataset(
        "gptilt/lol-ultimate-events-challenger-10m",
        name="events",
        split=split,
        streaming=True
    )

    con = duckdb.connect(db_path)
    if con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'events'").fetchone()[0] > 0:
        print("Warning: 'events' table already exists in the database. Operation aborted.")
        con.close()
        return

    batch = []
    inserted = 0
    created = False

    for idx, item in tqdm(enumerate(ds), ncols = rows, desc="Loading data into DuckDB"):
        if idx >= rows:
            break
        batch.append(item)

        if len(batch) >= batch_size:
            table = pa.Table.from_pylist(batch)
            con.register("batch_table", table)
            if not created:
                con.execute("CREATE TABLE events AS SELECT * FROM batch_table")
                created = True
                print(f"Created a batch of events with {len(batch)} rows.")
            else:
                con.execute("INSERT INTO events SELECT * FROM batch_table")
                print(f"Inserted a batch of events with {len(batch)} rows.")
            inserted += len(batch)
            batch = []

    if batch:
        table = pa.Table.from_pylist(batch)
        con.register("batch_table", table)
        if not created:
            con.execute("CREATE TABLE events AS SELECT * FROM batch_table")
            print(f"Created a batch of events with {len(batch)} rows.")
        else:
            con.execute("INSERT INTO events SELECT * FROM batch_table")
            print(f"Inserted a batch of events with {len(batch)} rows.")
        inserted += len(batch)

    con.close()
    print(f"Finished loading events table with {inserted} rows.")


def _load_champion_id_to_name() -> dict[int, str]:
    """Fetch champion metadata once and build id → name mapping."""
    resp = requests.get(CHAMPIONS_URL, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    mapping: dict[int, str] = {}
    for champ_key, champ_data in data["data"].items():
        champ_id = int(champ_data["key"])   # numeric ID
        champ_name = champ_data["name"]     # readable name
        mapping[champ_id] = champ_name

    return mapping


# Loaded ONCE when utils.py is imported
CHAMPION_ID_TO_NAME = _load_champion_id_to_name()


def get_champion_name(champion_id: int) -> str | None:
    """Return champion name given numeric ID (or None if missing)."""
    return CHAMPION_ID_TO_NAME.get(champion_id)
