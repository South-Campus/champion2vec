import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import duckdb
from tqdm import tqdm

import champion2vec.constants as const
import champion2vec.events2text as e2t

"""
How to run:
    1. Ensure you have a DuckDB file with event data in your data directory.
    2. Run the script from the command line, specifying the database filename:
        uv run preprocess_events.py --db your_events.duckdb
    3. The processed results will be saved as a new 'player_text' table
       inside the same database file.
Example:
    uv run ./pipelines/preprocess_events.py --db test_region_americas_all_rows.duckdb
"""


GRAMMAR_VERSION = (
    e2t.GRAMMAR_VERSION_V1
)  # currently used one, this will be manual versioning for now.

N_MATCHES = 100  # number of matches to process
RANDOM_SAMPLE = False  # deterministic vs random sampling
RANDOM_SEED = 42


def process_match(db_path_str, match_id):
    """
    Process a single match: open a read-only connection, query events,
    convert to text, and return a list of row tuples.
    Designed to run in a worker process.
    """
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        game = con.execute(
            f"""
            SELECT *
            FROM events
            WHERE matchId = ?
              AND type IN {e2t.EVENT_TYPES}
              AND NOT (type IN ('WARD_PLACED','WARD_KILL') AND wardType = 'UNDEFINED')          
              AND participantId IS NOT NULL
              AND participantId BETWEEN 1 AND 10
            ORDER BY timestamp ASC
        """,
            [match_id],
        ).df()

        if game.empty:
            return []

        participants = game["participantId"].unique()
        rows = []
        for pid in participants:
            try:
                header, text = e2t.player_events_to_text(
                    game, pid, grammar_version=GRAMMAR_VERSION
                )
            except Exception as e:
                print(f"[WARN] Failed match {match_id}, pid {pid}: {e}")
                continue
            rows.append(
                (
                    match_id,
                    int(pid),
                    GRAMMAR_VERSION,
                    header,
                    text,
                )
            )
        return rows
    finally:
        con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db", type=str, required=True, help="DuckDB filename in data/"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Number of parallel worker processes (default: CPU count)",
    )
    args = parser.parse_args()

    print(f"CPU cores (logical): {os.cpu_count()}")
    print(f"Using {args.workers} workers.\n")

    db_path = const.DATA_DIR / args.db
    db_path_str = str(db_path)

    print("Connecting to DuckDB...")
    con = duckdb.connect(db_path_str)

    # -------------------------------------------------
    # Ensure output table exists
    # -------------------------------------------------

    con.execute("""
        CREATE TABLE IF NOT EXISTS player_text (
            match_id TEXT,
            participant_id INTEGER,
            grammar_version TEXT,
            header TEXT,
            text TEXT
        )
    """)

    # -------------------------------------------------
    # Fetch match IDs with duration between 15 and 60 minutes
    # -------------------------------------------------

    print("Fetching match IDs (duration 15 to 60 min)...")
    match_ids = (
        con.execute("""
        WITH match_durations AS (
            SELECT
                matchId,
                (MAX(timestamp) - MIN(timestamp)) / 60000.0 AS duration_minutes
            FROM events
            GROUP BY matchId
        )
        SELECT DISTINCT matchId
        FROM match_durations
        WHERE duration_minutes BETWEEN 15 AND 60
        ORDER BY matchId
    """)
        .df()["matchId"]
        .tolist()
    )

    print(f"Found {len(match_ids)} matches (15 to 60 min).")

    # -------------------------------------------------
    # Optional: Sample matches
    # -------------------------------------------------

    if RANDOM_SAMPLE:
        random.seed(RANDOM_SEED)
        selected_match_ids = random.sample(match_ids, min(N_MATCHES, len(match_ids)))
    else:
        selected_match_ids = match_ids[:N_MATCHES]

    print(
        f"Processing {len(selected_match_ids)} matches with {args.workers} workers..."
    )

    # -------------------------------------------------
    # Optional: clean previous runs of same grammar
    # -------------------------------------------------

    con.execute(
        "DELETE FROM player_text WHERE grammar_version = ?",
        [GRAMMAR_VERSION],
    )

    # Close main connection before spawning workers to avoid lock conflicts
    con.close()

    # -------------------------------------------------
    # Process matches concurrently
    # -------------------------------------------------

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_match, db_path_str, mid): mid
            for mid in selected_match_ids
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Matches"):
            mid = futures[future]
            try:
                rows = future.result()
                if rows:
                    all_rows.extend(rows)
            except Exception as e:
                print(f"[ERROR] Match {mid}: {e}")

    # Reopen connection for inserts and subsequent operations
    con = duckdb.connect(db_path_str)

    # Batch insert all results
    if all_rows:
        con.executemany(
            """
            INSERT INTO player_text
            (match_id, participant_id, grammar_version, header, text)
            VALUES (?, ?, ?, ?, ?)
            """,
            all_rows,
        )
    print(f"Inserted {len(all_rows)} player rows.")

    # -------------------------------------------------
    # Build & save vocabulary
    # -------------------------------------------------

    print("Building vocabulary from player_text...")
    vocab_path = const.ARTIFACTS_DIR / f"vocab_{GRAMMAR_VERSION}.json"

    # Get Used item IDs for vocab generation, there are way too many items in the game that are not used in regular games.
    used_item_ids = set(
        con.execute("""
            SELECT DISTINCT itemId
            FROM events
            WHERE itemId IS NOT NULL
        """).df()["itemId"]
    )

    if GRAMMAR_VERSION == e2t.GRAMMAR_VERSION_V0:
        vocab = e2t.build_vocab(champions=None, items=used_item_ids)
    elif GRAMMAR_VERSION == e2t.GRAMMAR_VERSION_V1:
        vocab = e2t.build_vocab(champions=None, items=None)
    print(f"Vocabulary size: {len(vocab)} tokens")

    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2)
    print(f"Vocabulary saved to {vocab_path}")

    # Close connection at the end
    con.close()
    print(f"Done. 'player_text' table written to {db_path}")


if __name__ == "__main__":
    main()
