from datasets import load_dataset
import duckdb
import pyarrow as pa
import os
from tqdm import tqdm
import requests

def stream_to_duckdb(name, split="train_region_americas", cols = None, rows=1_000_000, batch_size=100_000):

    if name is not None:
        db_path = "data/" + name + ".duckdb"
    else:
        db_path = "data/" + split + "_" + str(len(cols) if cols is not None else "all") + "_" + str(rows) + ".duckdb"
    
    os.makedirs("data", exist_ok=True)
    
    ds = load_dataset(
        "gptilt/lol-ultimate-events-challenger-10m",
        name="events",
        split=split,
        streaming=True
    )

    if cols is not None:
        ds = ds.select_columns(cols)
        
    con = duckdb.connect(db_path)
    if con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'events'").fetchone()[0] > 0:
        print("Warning: 'events' table already exists in the database. Operation aborted.")
        con.close()
        return db_path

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
    return db_path

# League of Legends Data 
CHAMPIONS_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json"
ITEM_URL = "https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/item.json"

data_items = requests.get(ITEM_URL).json()
item_data = data_items["data"]  # dict of items

def item_id_to_name(item_id):
    item_id = str(item_id)
    if item_id in item_data:
        return item_data[item_id]["name"]
    return "UNKNOWN ITEM"

def item_name_to_id(item_name):
    for id_, item in item_data.items():
        if item["name"].lower() == item_name.lower():
            return int(id_)
    return -1

data_champions = requests.get(CHAMPIONS_URL).json()
champion_data = data_champions["data"]  # dict of champions

def champion_name_to_id(champion_name):
    for champ_id, champ_name in champion_id_to_name.items():
        if champ_name.lower() == champion_name.lower():
            return champ_id
    return -1

def champion_id_to_name(champion_id):
    for champ_name, champ_info in champion_data.items():
        if int(champ_info["key"]) == champion_id:
            return champ_name
    return "UNKNOWN CHAMPION"