import argparse
import random
import duckdb
from tqdm import tqdm

import champion2vec.constants as const
import champion2vec.events2text as e2t

"""
How to run:
    1. Ensure you have a DuckDB file with event data in your data directory.
    2. Run the script from the command line, specifying the database filename:
        uv run preprocess_events.py --db your_events.duckdb
    3. The processed results will be saved in a new DuckDB file named
       'processed_your_events.duckdb' in the same data directory, in the 'player_text' table.
Example:
    uv run preprocess_events.py --db test_region_americas.duckdb
"""


GRAMMAR_VERSION = "v0_full_state_inventory"

N_MATCHES = 100          # number of matches to process
RANDOM_SAMPLE = True    # deterministic vs random sampling
RANDOM_SEED = 42


EVENT_TYPES = (
    'CHAMPION_KILL',
    'CHAMPION_ASSIST',
    'ITEM_PURCHASED',
    'ITEM_UNDO',
    'ITEM_SOLD',
    'ITEM_DESTROYED',
    'LEVEL_UP',
    'WARD_PLACED',
    'WARD_KILL',
    'ELITE_MONSTER_KILL',
    'ELITE_MONSTER_ASSIST',
    'TURRET_PLATE_DESTROYED',
    'BUILDING_KILL',
    'BUILDING_ASSIST'
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, required=True, help="DuckDB filename in data/")
    args = parser.parse_args()
    
    db_path = const.DATA_DIR / args.db
    processed_path = const.DATA_DIR / f"processed_{args.db}"
    
    print("Connecting to DuckDB...")
    con_events = duckdb.connect(str(db_path), read_only=True)
    con_processed = duckdb.connect(str(processed_path))
    
    # -------------------------------------------------
    # Ensure output table exists
    # -------------------------------------------------

    con_processed.execute("""
        CREATE TABLE IF NOT EXISTS player_text (
            match_id TEXT,
            participant_id INTEGER,
            grammar_version TEXT,
            header TEXT,
            text TEXT
        )
    """)

    # -------------------------------------------------
    # Fetch match IDs with duration >= 15 minutes
    # -------------------------------------------------

    print("Fetching match IDs (duration >= 15 min)...")
    match_ids = con_events.execute("""
        WITH ts AS (
            SELECT
                matchId,
                gameStartTimestamp,
                timestamp/1000 AS timestamp_in_seconds
            FROM events
        ),
        match_durations AS (
            SELECT
                matchId,
                gameStartTimestamp,
                (MAX(timestamp_in_seconds) - MIN(timestamp_in_seconds))/60 AS calculated_duration_mins
            FROM ts
            GROUP BY matchId, gameStartTimestamp
        )
        SELECT DISTINCT matchId
        FROM match_durations
        WHERE calculated_duration_mins >= 15
        ORDER BY matchId
    """).df()["matchId"].tolist()

    print(f"Found {len(match_ids)} matches (>= 15 min).")

    # -------------------------------------------------
    # Sample matches
    # -------------------------------------------------

    if RANDOM_SAMPLE:
        random.seed(RANDOM_SEED)
        selected_match_ids = random.sample(match_ids, min(N_MATCHES, len(match_ids)))
    else:
        selected_match_ids = match_ids[:N_MATCHES]

    print(f"Processing {len(selected_match_ids)} matches...")

    # -------------------------------------------------
    # Optional: clean previous runs of same grammar
    # -------------------------------------------------

    con_processed.execute(
        "DELETE FROM player_text WHERE grammar_version = ?",
        [GRAMMAR_VERSION]
    )

    # -------------------------------------------------
    # Process matches
    # -------------------------------------------------

    for match_id in tqdm(selected_match_ids, desc="Matches"):
        game = con_events.execute(f"""
            SELECT *
            FROM events
            WHERE matchId = ?
              AND type IN {EVENT_TYPES}
              AND participantId IS NOT NULL 
              AND participantId != 0
            ORDER BY timestamp ASC
        """, [match_id]).df()

        if game.empty:
            continue

        participants = game["participantId"].unique()
        
        rows = []
        
        for pid in participants:
            try:
                header, text = e2t.player_events_to_text(game, pid)
            except Exception as e:
                print(f"[WARN] Failed match {match_id}, pid {pid}: {e}")
                continue

            rows.append((
                match_id,
                int(pid),
                GRAMMAR_VERSION,
                header,
                text
            ))

        if rows:
            con_processed.executemany(
                """
                INSERT INTO player_text
                (match_id, participant_id, grammar_version, header, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows
            )
    
    con_events.close()
    con_processed.close()
    print("Done.")


if __name__ == "__main__":
    main()