from datasets import load_dataset
import duckdb
from tqdm import tqdm
import pyarrow as pa
from champion2vec.constants import DATA_DIR, DATASET_NAME

DB_PATH = DATA_DIR / "events.duckdb"
TABLE_NAME = "events"
BATCH_SIZE = 10_000

# init another db with required cols
positions = ["positionX_"+str(i) for i in range(1,11)] + ["positionY_"+str(i) for i in range(1,11)]
minion_killed = ["minionsKilled_"+str(i) for i in range(1,11)] + ["jungleMinionsKilled_"+str(i) for i in range(1,11)]

championIds = ["championId_"+str(i) for i in range(1,11)]
currentGolds = ["currentGold_"+str(i) for i in range(1,11)]

COLS = (['matchId', 'timestamp', 'eventId', 'type', 'monsterType', 'itemId', 'participantId', 'victimId', 'positionX', 'positionY', 'wardType', 'level'] 
        + positions + minion_killed + championIds + currentGolds)


# -------------------------------------------------
# Helpers
# -------------------------------------------------

def table_exists(con, table_name: str) -> bool:
    return (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [table_name],
        ).fetchone()[0]
        > 0
    )


def ingest_split(con, split_name: str):
    print(f"\n=== Ingesting split: {split_name} ===")

    ds = load_dataset(
        DATASET_NAME,
        name="events",
        split=split_name,
        streaming=True,
    ).select_columns(COLS)

    batch = []
    inserted = 0
    exists = table_exists(con, TABLE_NAME)

    for row in tqdm(ds, desc=f"Streaming {split_name}"):
        batch.append(row)

        if len(batch) >= BATCH_SIZE:
            table = pa.Table.from_pylist(batch)
            con.register("batch_table", table)

            if not exists:
                con.execute(f"CREATE TABLE {TABLE_NAME} AS SELECT * FROM batch_table")
                exists = True
            else:
                con.execute(f"INSERT INTO {TABLE_NAME} SELECT * FROM batch_table")

            inserted += len(batch)
            batch.clear()

    # flush remainder
    if batch:
        table = pa.Table.from_pylist(batch)
        con.register("batch_table", table)

        if not exists:
            con.execute(f"CREATE TABLE {TABLE_NAME} AS SELECT * FROM batch_table")
        else:
            con.execute(f"INSERT INTO {TABLE_NAME} SELECT * FROM batch_table")

        inserted += len(batch)

    print(f"Inserted {inserted} rows from split {split_name}.")


# -------------------------------------------------
# Main pipeline
# -------------------------------------------------

def main():
    if DB_PATH.exists():
        raise RuntimeError(
            "events.duckdb already exists. Delete it to re-run download_events.py"
        )

    print("Discovering dataset splits...")
    meta = load_dataset(DATASET_NAME, split=None)
    splits = list(meta.keys())
    print(f"Found splits: {splits}")

    con = duckdb.connect(DB_PATH)

    for split in splits:
        ingest_split(con, split)

    con.close()
    print("\nAll splits ingested successfully.")
    print(f"DuckDB path: {DB_PATH}")


if __name__ == "__main__":
    main()