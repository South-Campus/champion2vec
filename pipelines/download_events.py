# pipelines/download_events.py
"""
Pipeline to download all data and store into a DuckDB database.
To download all the dataset takes 3 hours to run (50 Mbps download speed) and results in a ~1.4 GB DuckDB file.

Usage:
    uv run pipelines/download_events.py --all                         # Download all splits
    uv run pipelines/download_events.py --split test_region_americas  # Download specific split
    uv run pipelines/download_events.py --split test_region_americas --fresh   # Download the split, starting fresh (drops existing tables)
"""

import argparse
import logging
import math
from datasets import load_dataset, load_dataset_builder
import duckdb
from tqdm import tqdm
import pyarrow as pa
from champion2vec.constants import DATA_DIR, DATASET_NAME
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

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
    """Create tables only if they don't already exist (supports resume)."""
    con.execute(f"""
    CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
        {columns_sql},
        PRIMARY KEY (matchId, eventId)
    )
    """)

    # progress table: tracks rows_ingested per split so we can skip on resume
    con.execute(f"""
    CREATE TABLE IF NOT EXISTS {PROGRESS_TABLE} (
        split TEXT PRIMARY KEY,
        rows_ingested BIGINT DEFAULT 0,
        completed BOOLEAN DEFAULT FALSE
    )
    """)


def split_already_done(con, split_name: str) -> bool:
    result = con.execute(
        f"SELECT completed FROM {PROGRESS_TABLE} WHERE split = ?",
        [split_name],
    ).fetchone()
    return result is not None and result[0]


def get_rows_ingested(con, split_name: str) -> int:
    """Return the number of rows already ingested for a split (for resume)."""
    result = con.execute(
        f"SELECT rows_ingested FROM {PROGRESS_TABLE} WHERE split = ?",
        [split_name],
    ).fetchone()
    return result[0] if result else 0


def update_progress(con, split_name: str, rows_ingested: int, completed: bool = False):
    con.execute(f"""
        INSERT INTO {PROGRESS_TABLE} (split, rows_ingested, completed)
        VALUES (?, ?, ?)
        ON CONFLICT (split) DO UPDATE
        SET rows_ingested = excluded.rows_ingested,
            completed = excluded.completed
    """, [split_name, rows_ingested, completed])


def get_split_total_rows(split_name: str) -> int | None:
    """Try to get total row count for a split from dataset metadata."""
    try:
        builder = load_dataset_builder(DATASET_NAME, name="events")
        info = builder.info
        if info.splits and split_name in info.splits:
            return info.splits[split_name].num_examples
    except Exception as e:
        logger.warning(f"Could not fetch split info for '{split_name}': {e}")
    return None

# -------------------------------------------------
# Ingestion
# -------------------------------------------------

def ingest_split(con, split_name: str):
    if split_already_done(con, split_name):
        logger.info(f"Skipping {split_name} (already fully ingested)")
        return

    rows_already = get_rows_ingested(con, split_name)
    if rows_already > 0:
        logger.info(f"Resuming {split_name} from row {rows_already}")

    logger.info(f"=== Ingesting split: {split_name} ===")

    # Estimate total batches from dataset metadata
    total_rows = get_split_total_rows(split_name)
    if total_rows is not None:
        remaining_rows = max(total_rows - rows_already, 0)
        total_batches = math.ceil(remaining_rows / BATCH_SIZE)
        logger.info(
            f"Split '{split_name}': ~{total_rows} total rows, "
            f"~{rows_already} already ingested, "
            f"~{total_batches} batches remaining (batch size={BATCH_SIZE})"
        )
    else:
        total_batches = None
        logger.info(
            f"Split '{split_name}': total row count unknown, "
            f"{rows_already} already ingested"
        )

    ds = load_dataset(
        DATASET_NAME,
        name="events",
        split=split_name,
        streaming=True,
    ).select_columns(COLS)

    batch = []
    inserted = rows_already
    skipped = 0

    pbar = tqdm(
        total=total_batches,
        desc=f"Batches ({split_name})",
        unit="batch",
        mininterval=2.0,
    )

    for row in ds:
        # Skip rows that were already ingested in a previous run
        if skipped < rows_already:
            skipped += 1
            continue

        batch.append(row)

        if len(batch) >= BATCH_SIZE:
            table = pa.Table.from_pylist(batch)
            con.register("batch_table", table)
            con.execute(
                f"INSERT OR IGNORE INTO {TABLE_NAME} SELECT * FROM batch_table"
            )
            inserted += len(batch)
            batch.clear()

            # Checkpoint progress after each batch
            update_progress(con, split_name, inserted, completed=False)
            pbar.update(1)

    # flush remainder
    if batch:
        table = pa.Table.from_pylist(batch)
        con.register("batch_table", table)
        con.execute(
            f"INSERT OR IGNORE INTO {TABLE_NAME} SELECT * FROM batch_table"
        )
        inserted += len(batch)
        pbar.update(1)

    pbar.close()

    update_progress(con, split_name, inserted, completed=True)
    logger.info(f"Finished split {split_name}: {inserted} total rows ingested.")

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


def get_parquet_path(splits: list[str]) -> Path:
    """Generate Parquet path mirroring the DB path."""
    if set(splits) == set(VALID_SPLITS):
        return DATA_DIR / "parquet" / "all_regions_all_rows.parquet"
    if len(splits) == 1:
        return DATA_DIR / "parquet" / f"{splits[0]}_all_rows.parquet"
    else:
        splits_str = "_".join(sorted(splits))
        return DATA_DIR / "parquet" / f"{splits_str}_all_rows.parquet"


def export_to_parquet(con: duckdb.DuckDBPyConnection, parquet_path: Path):
    """Export the events table to a Parquet file."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"\nExporting '{TABLE_NAME}' to Parquet: {parquet_path}")
    con.execute(f"""
        COPY (SELECT * FROM {TABLE_NAME})
        TO '{parquet_path}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    logger.info(f"Parquet export done: {parquet_path}")


def main():
    parser = argparse.ArgumentParser(description="Download events data from HuggingFace")
    parser.add_argument("--all", action="store_true", help="Download all splits")
    parser.add_argument("--split", type=str, help=f"Download specific split. Options: {VALID_SPLITS}")
    parser.add_argument("--fresh", action="store_true", help="Drop existing tables and start fresh")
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

    logger.info(f"Splits to download: {splits}")

    db_path = get_db_path(splits)
    parquet_path = get_parquet_path(splits)
    logger.info(f"DuckDB path:  {db_path}")
    logger.info(f"Parquet path: {parquet_path}")

    con = duckdb.connect(str(db_path))

    if args.fresh:
        logger.info("--fresh flag set: dropping existing tables")
        con.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
        con.execute(f"DROP TABLE IF EXISTS {PROGRESS_TABLE}")

    ensure_events_table(con)

    # Log existing progress for visibility
    existing = con.execute(f"SELECT split, rows_ingested, completed FROM {PROGRESS_TABLE}").fetchall()
    if existing:
        logger.info("Existing ingestion progress found:")
        for split, rows, done in existing:
            status = "COMPLETED" if done else "IN PROGRESS"
            logger.info(f"  {split}: {rows} rows [{status}]")

    for split in splits:
        ingest_split(con, split)

    # -------------------------------------------------
    # Export to Parquet as a local backup
    # -------------------------------------------------
    export_to_parquet(con, parquet_path)

    con.close()
    logger.info("All splits ingested successfully.")
    logger.info(f"DuckDB path:  {db_path}")
    logger.info(f"Parquet path: {parquet_path}")
    logger.info(f"DuckDB table: {TABLE_NAME}")


if __name__ == "__main__":
    main()