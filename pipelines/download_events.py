# pipelines/download_events.py
"""
Pipeline to download all data and store into a DuckDB database.
To download all the dataset takes 3 hours to run (50 Mbps download speed) and results in a ~1.4 GB DuckDB file.

Usage:
    uv run pipelines/download_events.py --all                    # Download all splits
    uv run pipelines/download_events.py --split test_region_americas  # Download specific split
"""

import argparse
from datasets import load_dataset
import duckdb
from tqdm import tqdm
import pyarrow as pa
from champion2vec.constants import DATA_DIR, DATASET_NAME

# -------------------------------------------------
# Constants
# -------------------------------------------------

VALID_SPLITS = [
    "train_region_americas",
    "test_region_americas",
    "train_region_asia",
    "test_region_asia",
    "train_region_europe",
    "test_region_europe",
]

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

INT64_COLS = ["gameStartTimestamp"] 

COLS = TEXT_COLS + INT_COLS + INT64_COLS

def duckdb_type(col: str) -> str:
    if col in TEXT_COLS:
        return "TEXT"
    elif col in INT64_COLS:
        return "BIGINT"
    return "INTEGER"

columns_sql = ",\n    ".join(
        f"{col} {duckdb_type(col)}" for col in COLS
    )

# -------------------------------------------------
# Table management
# -------------------------------------------------
def ensure_events_table(con: duckdb.DuckDBPyConnection):
    con.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
    con.execute(f"DROP TABLE IF EXISTS {PROGRESS_TABLE}")

    con.execute(f"""
    CREATE TABLE {TABLE_NAME} (
        {columns_sql},
        PRIMARY KEY (matchId, eventId)
    )
    """)

    # progress table
    con.execute(f"""
    CREATE TABLE {PROGRESS_TABLE} (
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

def get_db_path(splits: list[str]) -> str:
    """Generate DB path based on splits being downloaded."""
    if set(splits) == set(VALID_SPLITS):
        return DATA_DIR / "all_regions_all_rows.duckdb"
    
    if len(splits) == 1:
        return DATA_DIR / f"{splits[0]}_all_rows.duckdb"
    else:
        splits_str = "_".join(sorted(splits))
        return DATA_DIR / f"{splits_str}_all_rows.duckdb"


def main():
    parser = argparse.ArgumentParser(description="Download events data from HuggingFace")
    parser.add_argument("--all", action="store_true", help="Download all splits")
    parser.add_argument("--split", type=str, help=f"Download specific split. Options: {VALID_SPLITS}")
    args = parser.parse_args()

    if not args.all and not args.split:
        parser.error("Must specify either --all or --split")

    if args.all and args.split:
        parser.error("Cannot specify both --all and --split")

    if args.split and args.split not in VALID_SPLITS:
        parser.error(f"Invalid split '{args.split}'. Must be one of: {VALID_SPLITS}")

    # Determine which splits to download
    if args.all:
        splits = VALID_SPLITS
    else:
        splits = [args.split]

    print(f"Splits to download: {splits}")

    db_path = get_db_path(splits)
    print(f"DuckDB path: {db_path}")

    con = duckdb.connect(str(db_path))

    # create table once (safe to re-run)
    ensure_events_table(con)

    for split in splits:
        ingest_split(con, split)

    con.close()
    print("\nAll splits ingested successfully.")
    print(f"DuckDB path: {db_path}")
    print(f"DuckDB table: {TABLE_NAME}")


if __name__ == "__main__":
    main()