# Dataset Explanation

* **Ultimate events (10M rows):**  
  https://huggingface.co/datasets/gptilt/lol-ultimate-events-challenger-10m

Each row in the dataset is a **single in-game event** from a high-elo League of Legends match (Challenger).  
A match will typically have **hundreds of events**, so the same `matchId` appears many times.

---

## Match-level Identifiers

| Field | Description | Example |
|---|---|---|
| `matchId` | Unique identifier for each match. Encodes the region and a numeric match ID. | `NA1_5257693659` |
| `gameVersion` | The version of the game when the match was played. | `15.6.1` |

---

## Event-level Columns

| Field | Description | Notes |
|---|---|---|
| `timestamp` | When the event occurred in milliseconds since game start. | Divide by `1000` for seconds, `60000` for minutes |
| `type` | The type of event. | `CHAMPION_KILL`, `ITEM_PURCHASED`, `ELITE_MONSTER_KILL`, etc. |
| `participantId` | ID of the player involved in the event. Ranges from 1–10. Each id stands for a specific champion class (1,6 for Top Lane champions for instance)| May be `NaN` for team-level events. `1–5` = team 1, `6–10` = team 2 |
| `teamId` | The team associated with the event. | `100` = Blue team, `200` = Red team |

---

## Kill-related Columns

Relevant when `type == "CHAMPION_KILL"`.

| Field | Description | Notes |
|---|---|---|
| `killerId` | `participantId` of the player who secured the kill. | Values 1–10 |
| `killerTeamId` | Team ID of the killer. | `100` or `200` |
| `killType` | Categorizes the kill. | `KILL_NORMAL`, `KILL_MULTI`, `KILL_FIRST_BLOOD` |
| `killStreakLength` | Current kill streak of the killer at the time of the event. | `1` for a single kill, increases for consecutive kills |

---

## Objective / Structure Columns

Relevant when `type` is `ELITE_MONSTER_KILL` or `BUILDING_KILL`.

| Field | Description | Examples |
|---|---|---|
| `monsterType` | Type of neutral monster killed. | `DRAGON`, `RIFTHERALD`, `BARON_NASHOR` |
| `towerType` | Specific type of tower in building kill events. | `OUTER_TURRET`, `INNER_TURRET`, `BASE_TURRET` |
| `buildingType` | Generic classification for building kills. | `TOWER_BUILDING`, `INHIBITOR_BUILDING` |

---

## Spatial Columns

| Field | Description | Notes |
|---|---|---|
| `positionX` | X coordinate on the game map. | Ranges from ~0 to ~15000 on Summoner's Rift |
| `positionY` | Y coordinate on the game map. | Ranges from ~0 to ~15000 on Summoner's Rift |

---

## Outcome / Derived Columns

| Field | Description | Notes |
|---|---|---|
| `winningTeam` | Which team won the match. | `100` (Blue) or `200` (Red). Meaningful only on the last event row of a match |
| `calculated_duration_mins` | Match duration in minutes. Derived column, not in raw dataset. | Computed as `max(timestamp) / 60000` per `matchId` |

---

## Per-player Static Columns (per match)

These columns describe the 10 players in the match. They do not change per event — they are repeated for all events of that match.

| Field | Description | Notes |
|---|---|---|
| `summoner1Id_1` to `summoner1Id_10` | First summoner spell of each player. | Numeric spell IDs mappable via Riot static data (e.g. Flash, Ignite) |
| `summoner2Id_1` to `summoner2Id_10` | Second summoner spell of each player. | Numeric spell IDs mappable via Riot static data |
| `championId_1` to `championId_10` | Champion ID of each player. Always 10 unique values per match. | 

---

## Per-player End-of-game Columns

Most useful when filtered on `type == "GAME_END"` to get final game state snapshots.

| Field | Description | Notes |
|---|---|---|
| `xp_1` to `xp_10` | Experience points per player at end of match. | Useful for comparing level progression and team XP totals |

---

## Creep Score and Gold Fields

Per-minute snapshots sampled at minute granularity (`timestamp // 60000`).

| Field | Description | Sequencing Treatment |
|---|---|---|
| `minionsKilled_{i}` (i = 1–10) | Lane minion CS for participant `i`. Continuous integer. | Binned into discrete tokens in steps of 10: `CS_LANE_0`, `CS_LANE_1_10`, ..., `CS_LANE_250_PLUS` |
| `jungleMinionsKilled_{i}` (i = 1–10) | Jungle monster CS for participant `i`. Participants 2 and 7 are typically junglers. | Binned into discrete tokens in steps of 10: `CS_JUNGLE_0`, `CS_JUNGLE_1_10`, ..., `CS_JUNGLE_250_PLUS` |
| `currentGold_{i}` (i = 1–10) | Current unspent gold for participant `i`. Continuous integer. | Binned using a hybrid approach — finer bins at low values informed by item cost thresholds, coarser at high values: `G_0_49`, `G_50_74`, ..., `G_3500_PLUS` |

---

## Event Types Used in Sequencing

The following event types are filtered from the raw events table during preprocessing (`pipelines/preprocess_events.py`). Only events with a non-null, non-zero `participantId` are kept — meaning only player-attributed events are included.

| Event Type | Description |
|---|---|
| `CHAMPION_KILL` | A champion was killed. The participant is the killer. |
| `CHAMPION_ASSIST` | A champion assisted in a kill. The participant is the assister. |
| `ITEM_PURCHASED` | A participant purchased an item from the shop. |
| `ITEM_UNDO` | A participant undid a recent item purchase. |
| `ITEM_SOLD` | A participant sold an item back to the shop. |
| `ITEM_DESTROYED` | An item was destroyed (e.g. consumed or transformed). |
| `LEVEL_UP` | A participant leveled up. |
| `WARD_PLACED` | A participant placed a ward on the map. |
| `WARD_KILL` | A participant destroyed an enemy ward. |
| `ELITE_MONSTER_KILL` | A participant landed the killing blow on an elite monster (Dragon, Baron, Herald, etc.). |
| `ELITE_MONSTER_ASSIST` | A participant assisted in killing an elite monster. |
| `TURRET_PLATE_DESTROYED` | A participant destroyed a turret plate. |
| `BUILDING_KILL` | A participant destroyed a building (turret, inhibitor, nexus). |
| `BUILDING_ASSIST` | A participant assisted in destroying a building. |

### Notes

- Events are ordered by `timestamp ASC` per match before sequencing
- Only matches with a calculated duration **≥ 15 minutes** are included
- Events without a valid `participantId` (null or 0) are excluded — these are typically environmental or team-level events not attributable to a single player


