import functools

import requests
import champion2vec.constants as consts

from datasets import load_dataset
import duckdb
import pyarrow as pa
from tqdm import tqdm


# used in notebooks for fast loading dataset with different columns
def stream_to_duckdb(
    name, split="train_region_americas", cols=None, rows=1_000_000, batch_size=100_000
):
    if name is not None:
        db_path = consts.DATA_DIR / (name + ".duckdb")
    else:
        db_path = consts.DATA_DIR / (
            split
            + "_"
            + str(len(cols) if cols is not None else "all")
            + "_"
            + str(rows)
            + ".duckdb"
        )

    ds = load_dataset(
        "gptilt/lol-ultimate-events-challenger-10m",
        name="events",
        split=split,
        streaming=True,
    )

    if cols is not None:
        ds = ds.select_columns(cols)

    con = duckdb.connect(db_path)
    if (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'events'"
        ).fetchone()[0]
        > 0
    ):
        print(
            "Warning: 'events' table already exists in the database. Operation aborted."
        )
        con.close()
        return db_path

    batch = []
    inserted = 0
    created = False

    for idx, item in tqdm(enumerate(ds), ncols=rows, desc="Loading data into DuckDB"):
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


@functools.lru_cache(maxsize=1)
def _item_data() -> dict:
    return requests.get(consts.ITEM_URL).json()["data"]


@functools.lru_cache(maxsize=1)
def _champion_data() -> dict:
    return requests.get(consts.CHAMPIONS_URL).json()["data"]


def item_id_to_name(item_id):
    item_data = _item_data()
    item_id = str(item_id)
    if item_id in item_data:
        return item_data[item_id]["name"]
    return "UNKNOWN ITEM"


def item_name_to_id(item_name):
    item_data = _item_data()
    for id_, item in item_data.items():
        if item["name"].lower() == item_name.lower():
            return int(id_)
    return -1


def champion_name_to_id(champion_name):
    champion_data = _champion_data()
    for champ_name, champ_info in champion_data.items():
        if champ_name.lower() == champion_name.lower():
            return int(champ_info["key"])
    return -1


def champion_id_to_name(champion_id):
    champion_data = _champion_data()
    for champ_name, champ_info in champion_data.items():
        if int(champ_info["key"]) == champion_id:
            return champ_name
    return "UNKNOWN CHAMPION"


def get_item_ids() -> set:
    return set(_item_data().keys())


def get_champion_ids() -> set:
    champion_data = _champion_data()
    return {c["key"] for c in champion_data.values()}


def champion_id_to_tag(champion_id: int) -> list[str]:
    """Return champion tags for a champion ID, or an empty list when missing."""
    try:
        champion_id = int(champion_id)
    except (TypeError, ValueError):
        return []

    champion_data = _champion_data()
    for champ_info in champion_data.values():
        if int(champ_info["key"]) == champion_id:
            tags = champ_info.get("tags", [])
            return sorted(tags) if isinstance(tags, list) else []
    return []


# Participant ID → Position mapping (1–5 blue team, 6–10 red team; same order on both sides)
_PARTICIPANT_POSITION = {
    1: "Top Lane",
    2: "Jungle",
    3: "Mid Lane",
    4: "ADC",
    5: "Support",
    6: "Top Lane",
    7: "Jungle",
    8: "Mid Lane",
    9: "ADC",
    10: "Support",
}


def participant_id_to_position(participant_id: int) -> str:
    """Return the position name for a participant ID (1–10).

    IDs 1–5 are the blue team and 6–10 are the red team;
    the position order is identical on both sides (Top, Jungle, Mid, ADC, Support).

    Returns "UNKNOWN POSITION" for IDs outside the expected range.
    """
    return _PARTICIPANT_POSITION.get(participant_id, "UNKNOWN POSITION")
