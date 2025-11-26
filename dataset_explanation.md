# Dataset Explanation

* **Ultimate events (10M rows):**  
  https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m

Each row in the dataset is a **single in-game event** from a high-elo League of Legends match (Challenger).  
A match will typically have **hundreds of events**, so the same `matchId` appears many times.

---

# Columns

Below we group columns by what they describe.

---

## Match-level identifiers

### `matchId`
Unique identifier for each match.  
Example: `NA1_5257693659`  
This encodes the **region** (e.g. `NA1`) and a numeric match ID.

### `gameVersion`
The version of the game when the match was played.  
Example: `13.11.1.5465.5463`

> Note: In the LoL ecosystem, versions like `15.6` correspond to a specific year/patch cycle (e.g., patch 15.6 is in 2025).

---

## Event-level columns

### `timestamp`
When the event occurred, in **milliseconds** since game start.

- `1000` milliseconds = `1` second  
- You can convert to seconds or minutes via:
  - `timestamp_seconds = timestamp / 1000`
  - `timestamp_minutes = timestamp / 60000`

### `type`
The type of event. Examples include:

- `CHAMPION_KILL`
- `ITEM_PURCHASED`
- `ELITE_MONSTER_KILL`
- `BUILDING_KILL`

This is the primary way to filter for specific events (kills, game updates, purchases, etc.).

### `participantId`
ID of the player involved in the event.

- Ranges from **1 to 10** for standard 5v5 matches.
- This ID is *per match* and lines up with the per-player columns (`championId_1` … `championId_10`, etc.).

If an event is more team-level (like an objective), this may be `NaN` or only indicate a single main participant.

### `teamId`
The team associated with the event, when applicable.

- Typically:
  - `100` = 1st team
  - `200` = 2nd team
- Useful for aggregating things like bounty events etc. per team.

---

## Kill-related columns

These columns are especially relevant when `type == "CHAMPION_KILL"`.

### `killerId`
The `participantId` of the killer (player who secured the kill).

- Values from 1–10.

### `killerTeamId`
The team ID (`100` / `200`) of the killer.

- Very useful for aggregating kills per team, or for elite monster kills (Baron, Dragon, etc.).

### `killType`
Categorizes the kill. Examples are typically things like:

- `KILL_NORMAL`
- `KILL_MULTI`
- `KILL_FIRST_BLOOD`  
  (Exact values depend on the underlying Riot event definitions.)

This allows differentiation between first blood, multi-kills, etc.

### `killStreakLength`
The current kill streak of the killer at the time of the event.

- `1` for a single kill.
- Increases for consecutive kills without dying.

---

## Objective / structure columns

These are mostly relevant when `type` is something like `ELITE_MONSTER_KILL` or `BUILDING_KILL`.

### `monsterType`
Type of neutral monster killed. Examples:

- `DRAGON`
- `RIFTHERALD`
- `BARON_NASHOR`

Used to analyze objective control (Dragons, Barons, etc.).

### `towerType`
More specific type of tower in `BUILDING_KILL` events. Examples:

- `OUTER_TURRET`
- `INNER_TURRET`
- `BASE_TURRET`

Helps you see which line of defenses is being taken down.

### `buildingType`
More generic classification for building kills. Examples:

- `TOWER_BUILDING`
- `INHIBITOR_BUILDING`

Often used together with `towerType` to distinguish between turrets and inhibitors.

---

## Spatial columns

### `positionX`, `positionY`
The X and Y coordinates on the game map for the event.

- Coordinates roughly span from near `0` up to ~`15000` on Summoner’s Rift.
- They let you visualize **where** kills, wards, and objectives happen.

In the analysis notebook, these are often used for scatter plots or heatmaps to see positional patterns.

---

## Outcome / derived columns

### `winningTeam`
Indicates which team won the match.

- Typically `100` (Blue) or `200` (Red).
- This value is meaningful for the **last event row** of a match; in earlier events it may be `NaN`.

Often used to:

- Label matches or players as “win” vs “loss”.
- Filter events only from the winning or losing team.

### `calculated_duration_mins` (derived)
A convenience column created during analysis (not part of the raw dataset) that represents the match duration in minutes.

- Typically computed from the maximum `timestamp` per `matchId` and divided by `60000`.
- Useful for comparing match lengths or normalizing per-minute stats.

---

## Per-player static columns (per match)

These columns describe the **10 players in the match**. They do *not* change per event; they are repeated for all events of that match.

### `summoner1Id_1` to `summoner1Id_10`  
### `summoner2Id_1` to `summoner2Id_10`

Two summoner spells per player:

- `summoner1Id_X` = first summoner spell of player X  
- `summoner2Id_X` = second summoner spell of player X

Where `X` is from `1` to `10` matching the `participantId`.

The values are numeric spell IDs (e.g., Flash, Ignite, Smite). These can be mapped to human-readable spell names using Riot’s static data.

### `championId_1` to `championId_10`

These are the **champion IDs** of the players in the match. There are always **10 unique values per match** here.

- `championId_1` = champion of participant `1`
- …
- `championId_10` = champion of participant `10`

These IDs can be mapped to names using Riot’s Data Dragon API:

- Champion metadata URL (for a specific patch):  
  `https://ddragon.leagueoflegends.com/cdn/15.6.1/data/en_US/champion.json`

From that JSON, you can build a mapping:

- `championId` → `championName`  
  (e.g., `157 → "Yasuo"`)

---

## Per-player end-of-game columns (example: experience)

In the analysis notebook, the following columns are used on `GAME_END` events:

### `xp_1` to `xp_10`

Experience points per player at (or near) the end of the match:

- `xp_1` = XP of participant 1
- …
- `xp_10` = XP of participant 10

These let you compare how far each player advanced during the game (e.g., who reached higher levels faster, which team ended with more total XP, etc.).

> Note: These columns are particularly useful when filtered on rows where `type == "GAME_END"` so you only see final game state snapshots.

---
