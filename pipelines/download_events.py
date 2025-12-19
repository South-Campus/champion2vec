# pipelines/download_events.py
"""
Pipeline to download all data and store into a DuckDB database.
Takes 3 hours to run and results in a ~1.4 GB DuckDB file.
"""


from datasets import load_dataset
import duckdb
from tqdm import tqdm
import pyarrow as pa
from champion2vec.constants import DATA_DIR, DATASET_NAME

# -------------------------------------------------
# Constants
# -------------------------------------------------

DB_PATH = DATA_DIR / "events.duckdb"
TABLE_NAME = "events"
BATCH_SIZE = 10_000
PROGRESS_TABLE = "ingestion_progress"

# -------------------------------------------------
# Column selection
# -------------------------------------------------

positions = ["positionX_"+str(i) for i in range(1,11)] + ["positionY_"+str(i) for i in range(1,11)]
minion_killed = ["minionsKilled_"+str(i) for i in range(1,11)] + ["jungleMinionsKilled_"+str(i) for i in range(1,11)]

championIds = ["championId_"+str(i) for i in range(1,11)]
currentGolds = ["currentGold_"+str(i) for i in range(1,11)]

TEXT_COLS = ["matchId", "type", "monsterType", "wardType"]

INT_COLS = ["timestamp", "eventId", "itemId", "participantId", "victimId", "level", "positionX", "positionY"] + positions + minion_killed + championIds + currentGolds

COLS = TEXT_COLS + INT_COLS

def duckdb_type(col: str) -> str:
    if col in TEXT_COLS:
        return "TEXT"
    return "INTEGER"

columns_sql = ",\n    ".join(
        f"{col} {duckdb_type(col)}" for col in COLS
    )

# -------------------------------------------------
# Table management
# -------------------------------------------------
def ensure_events_table(con: duckdb.DuckDBPyConnection):
    con.execute(f"""
    CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
        {columns_sql},
        PRIMARY KEY (matchId, eventId)
    )
    """)

    # progress table
    con.execute(f"""
    CREATE TABLE IF NOT EXISTS {PROGRESS_TABLE} (
        split TEXT PRIMARY KEY
    )
    """)

def split_already_done(con, split_name: str) -> bool:
    return con.execute(
        f"SELECT 1 FROM {PROGRESS_TABLE} WHERE split = ?",
        [split_name],
    ).fetchone() is not None


def mark_split_done(con, split_name: str):
    con.execute(
        f"INSERT OR IGNORE INTO {PROGRESS_TABLE} VALUES (?)",
        [split_name],
    )

# -------------------------------------------------
# Ingestion
# -------------------------------------------------

def ingest_split(con, split_name: str):
    if split_already_done(con, split_name):
        print(f"Skipping {split_name} (already ingested)")
        return

    print(f"\n=== Ingesting split: {split_name} ===")

    ds = load_dataset(
        DATASET_NAME,
        name="events",
        split=split_name,
        streaming=True,
    ).select_columns(COLS)

    batch = []
    inserted = 0

    for row in tqdm(ds, desc=f"Streaming {split_name}", mininterval=5.0):
        batch.append(row)

        if len(batch) >= BATCH_SIZE:
            table = pa.Table.from_pylist(batch)
            con.register("batch_table", table)

            con.execute(
                f"INSERT OR IGNORE INTO {TABLE_NAME} SELECT * FROM batch_table"
            )

            inserted += len(batch)
            batch.clear()

    # flush remainder
    if batch:
        table = pa.Table.from_pylist(batch)
        con.register("batch_table", table)

        con.execute(
                f"INSERT OR IGNORE INTO {TABLE_NAME} SELECT * FROM batch_table"
            )

        inserted += len(batch)

    mark_split_done(con, split_name)
    print(f"Finished split {split_name}: inserted {inserted} rows.")


# -------------------------------------------------
# Main pipeline
# -------------------------------------------------

def main():
    print("Discovering dataset splits...")
    meta = load_dataset(DATASET_NAME, split=None)
    splits = list(meta.keys())
    print(f"Found splits: {splits}")

    con = duckdb.connect(DB_PATH)

    # create table once (safe to re-run)
    ensure_events_table(con)

    for split in splits:
        ingest_split(con, split)

    con.close()
    print("\nAll splits ingested successfully.")
    print(f"DuckDB path: {DB_PATH}")


if __name__ == "__main__":
    main()