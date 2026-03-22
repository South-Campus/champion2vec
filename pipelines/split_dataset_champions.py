"""
Split all_regions_all_rows.duckdb into train and test databases by champion ID.

Test champions are held out entirely from training so we can evaluate whether
the model's embeddings generalise to unseen champions.

Only player_text table rows

How to run:
    uv run pipelines/split_dataset_champions.py

Output:
    data/ds_train.duckdb  — all rows EXCEPT test champions
    data/ds_test.duckdb   — only test champion rows
"""

import duckdb
from champion2vec.constants import DATA_DIR

SOURCE_DB = "all_regions_all_rows.duckdb"

# Held-out test champions (3 per position, 15 total)
# Selected from the 100-300 row range to ensure stable embeddings
TEST_CHAMPION_IDS = {
    # ADC
    895,  # Nilah     (159 rows)
    29,  # Twitch    (286 rows)
    96,  # KogMaw    (218 rows)
    # Jungle
    77,  # Udyr      (274 rows)
    63,  # Brand     (218 rows)
    20,  # Nunu      (292 rows)
    # Mid Lane
    711,  # Vex       (179 rows)
    90,  # Malzahar  (191 rows)
    127,  # Lissandra (206 rows)
    # Support
    26,  # Zilean    (274 rows)
    25,  # Morgana   (135 rows)
    44,  # Taric     (152 rows)
    # Top Lane
    54,  # Malphite  (297 rows)
    2,  # Olaf      (279 rows)
    23,  # Tryndamere(256 rows)
}


def main():
    source_path = DATA_DIR / SOURCE_DB
    train_path = DATA_DIR / "ds_train.duckdb"
    test_path = DATA_DIR / "ds_test.duckdb"

    if not source_path.exists():
        raise FileNotFoundError(f"Source database not found: {source_path}")

    id_list = ", ".join(str(cid) for cid in sorted(TEST_CHAMPION_IDS))
    champion_filter = (
        f"regexp_extract(header, 'championID_(\\d+)', 1)::INTEGER IN ({id_list})"
    )

    for out_path, label, where in [
        (train_path, "train", f"NOT ({champion_filter})"),
        (test_path, "test", champion_filter),
    ]:
        if out_path.exists():
            out_path.unlink()
            print(f"Removed existing {out_path.name}")

        out_con = duckdb.connect(str(out_path))
        out_con.execute(f"ATTACH '{source_path}' AS src (READ_ONLY)")
        out_con.execute(
            f"CREATE TABLE player_text AS SELECT * FROM src.player_text WHERE {where}"
        )
        out_con.execute("DETACH src")

        row_count = out_con.execute("SELECT COUNT(*) FROM player_text").fetchone()[0]
        out_con.close()
        print(f"Created {out_path.name} ({label}): {row_count} rows in player_text")

    # Summary
    con = duckdb.connect(str(source_path), read_only=True)
    total = con.execute("SELECT COUNT(*) FROM player_text").fetchone()[0]
    con.close()
    print(f"\nSource total: {total} rows")
    print(f"Test champion IDs ({len(TEST_CHAMPION_IDS)}): {sorted(TEST_CHAMPION_IDS)}")


if __name__ == "__main__":
    main()
