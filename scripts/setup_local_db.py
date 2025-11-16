import os
import duckdb
from datasets import load_dataset
import pyarrow as pa


def init_db(name = None, split="train_region_americas", cols=None, rows=20000, batch_size=5000):
    if name is not None:
        db_path = "data/" + name + ".duckdb"
    else:
        db_path = "data/" + split + "_" + str(len(cols) if cols is not None else "all") + "_" + str(rows) + ".duckdb"
        
    ds = load_dataset(
        "gptilt/lol-ultimate-events-challenger-10m",
        name="events",
        split=split,
        streaming=True
    )
    if cols is not None:
        ds = ds.select_columns(cols)

    os.makedirs("data", exist_ok=True)
    con = duckdb.connect(db_path)
    con.execute("DROP TABLE IF EXISTS events;")

    batch = []
    inserted = 0
    created = False

    for idx, item in enumerate(ds):
        if idx >= rows:
            break
        batch.append(item)

        if len(batch) >= batch_size:
            table = pa.Table.from_pylist(batch)
            batch_len = len(batch)
            con.register("batch_table", table)
            if not created:
                con.execute("CREATE TABLE events AS SELECT * FROM batch_table")
                created = True
                print(f"Created events table with {batch_len} rows.")
            else:
                con.execute("INSERT INTO events SELECT * FROM batch_table")
                print(f"Inserted {batch_len} - Total inserted: {inserted + batch_len}")
            inserted += batch_len
            batch = []

    # Insert any remaining items
    if batch:
        table = pa.Table.from_pylist(batch)
        con.register("batch_table", table)
        batch_len = len(batch)
        if not created:
            con.execute("CREATE TABLE events AS SELECT * FROM batch_table")
            created = True
            print(f"Created events table with {batch_len} rows.")
        else:
            con.execute("INSERT INTO events SELECT * FROM batch_table")
            print(f"Inserted {batch_len} - Total inserted: {inserted + batch_len}")
        inserted += batch_len

    con.close()
    print(f"Finished loading events table with {inserted} rows.")

    return db_path
